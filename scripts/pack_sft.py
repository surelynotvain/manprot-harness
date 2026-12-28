"""Pack ChatML + <think> conversations into fixed-width SFT arrays (train/val ids.bin + mask.bin + meta.json).

Usage: python scripts/pack_sft.py --tokenizer tokenizer/tokenizer.json --src rows.jsonl --out pack

Features:
- Supervises ONLY assistant tokens (including <think>...</think>, final answer, and <|im_end|>).
- Packs multiple shorter conversations into each (seq_len + 1) row separated by <|endoftext|> (masked 0) to avoid wasting compute on padding.
- Deterministic hash split (val_per_mille) so validation never leaks into train across rebuilds.
- Emits sha256 digests in meta.json verified by scripts/sft.py before training starts.
"""
import argparse, gzip, hashlib, json, os, random, sys, zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from menro.chat import encode_conversation, special_ids
from tokenizers import Tokenizer


def open_jsonl(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.name.endswith(".gz") else open(path, "r", encoding="utf-8")


def pack_split(examples: list[tuple[list[int], list[int]]], seq_len: int, pad_id: int, eos_id: int, out_dir: Path, split: str):
    row_width = seq_len + 1
    rows_ids: list[np.ndarray] = []
    rows_mask: list[np.ndarray] = []

    cur_ids: list[int] = []
    cur_mask: list[int] = []
    sup_tokens = 0
    dropped_too_long = 0

    def flush():
        nonlocal cur_ids, cur_mask
        if not cur_ids:
            return
        r_ids = np.full(row_width, pad_id, dtype=np.uint16)
        r_mask = np.zeros(row_width, dtype=np.uint8)
        n = min(len(cur_ids), row_width)
        r_ids[:n] = np.asarray(cur_ids[:n], dtype=np.uint16)
        r_mask[:n] = np.asarray(cur_mask[:n], dtype=np.uint8)
        if int(r_mask[1:].sum()) > 0:
            rows_ids.append(r_ids)
            rows_mask.append(r_mask)
        cur_ids, cur_mask = [], []

    for ids, mask in examples:
        if len(ids) > row_width:
            dropped_too_long += 1
            continue
        if int(sum(mask[1:])) == 0:
            continue
        need = len(ids) + (1 if cur_ids else 0)
        if cur_ids and len(cur_ids) + need > row_width:
            flush()
        if cur_ids:
            cur_ids.append(eos_id)
            cur_mask.append(0)
        cur_ids.extend(ids)
        cur_mask.extend(mask)
        sup_tokens += sum(mask)
    flush()

    ids_arr = np.stack(rows_ids) if rows_ids else np.zeros((0, row_width), dtype=np.uint16)
    mask_arr = np.stack(rows_mask) if rows_mask else np.zeros((0, row_width), dtype=np.uint8)
    ids_path = out_dir / f"{split}_ids.bin"
    mask_path = out_dir / f"{split}_mask.bin"
    ids_arr.tofile(ids_path)
    mask_arr.tofile(mask_path)

    return {
        "rows": int(len(ids_arr)),
        "examples": len(examples) - dropped_too_long,
        "dropped_too_long": dropped_too_long,
        "supervised_tokens": int(mask_arr[:, 1:].sum()) if len(mask_arr) else 0,
        "total_tokens": int(len(ids_arr) * seq_len),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--src", action="append", required=True, help="JSONL or JSONL.GZ files with {'messages': [...]}")
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--val-per-mille", type=int, default=20, help="conversations per 1000 sent to val")
    ap.add_argument("--split-salt", default="", help="name an independent validation split for previously partitioned data")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tok_path = Path(a.tokenizer).resolve()
    tok = Tokenizer.from_file(str(tok_path))
    sp = special_ids(tok)
    tok_sha = sha256_file(tok_path)

    tr_ex, va_ex = [], []
    seen_val_keys: set[str] = set()
    stats = {"think_turns": 0, "nothink_turns": 0, "sources": {}, "validation_sources": {}}

    for src_str in a.src:
        p = Path(src_str).resolve()
        cnt = 0
        val_count = 0
        with open_jsonl(p) as fh:
            for line in fh:
                if not line.strip():
                    continue
                d = json.loads(line)
                msgs = d.get("messages")
                if not msgs:
                    continue
                for m in msgs:
                    if m.get("role") == "assistant":
                        if (m.get("reasoning") or "").strip():
                            stats["think_turns"] += 1
                        else:
                            stats["nothink_turns"] += 1
                ids, mask = encode_conversation(tok, msgs, add_generation_prompt=False, append_eos=False)
                key = str(d.get("id") or json.dumps(msgs[0], ensure_ascii=False))
                if a.split_salt:
                    digest = hashlib.blake2b(f"{a.split_salt}\0{key}".encode(), digest_size=8).digest()
                    split_hash = int.from_bytes(digest, "big")
                else:
                    split_hash = zlib.crc32(key.encode())
                if split_hash % 1000 < a.val_per_mille:
                    if key not in seen_val_keys:
                        seen_val_keys.add(key)
                        va_ex.append((ids, mask))
                        val_count += 1
                else:
                    tr_ex.append((ids, mask))
                cnt += 1
        stats["sources"][str(p)] = cnt
        stats["validation_sources"][str(p)] = val_count

    rng = random.Random(a.seed)
    rng.shuffle(tr_ex)
    rng.shuffle(va_ex)

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tr_meta = pack_split(tr_ex, a.seq_len, sp["<|pad|>"], sp["<|endoftext|>"], out, "train")
    va_meta = pack_split(va_ex, a.seq_len, sp["<|pad|>"], sp["<|endoftext|>"], out, "val")

    meta = {
        "tokenizer": str(tok_path),
        "tokenizer_sha256": tok_sha,
        "seq_len": a.seq_len,
        "row_width": a.seq_len + 1,
        "split_salt": a.split_salt,
        "pad_id": sp["<|pad|>"],
        "eos_id": sp["<|endoftext|>"],
        "special_ids": sp,
        "train": tr_meta,
        "val": va_meta,
        "stats": stats,
        "sha256": {
            "train_ids.bin": sha256_file(out / "train_ids.bin"),
            "train_mask.bin": sha256_file(out / "train_mask.bin"),
            "val_ids.bin": sha256_file(out / "val_ids.bin"),
            "val_mask.bin": sha256_file(out / "val_mask.bin"),
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
