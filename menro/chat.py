"""ChatML + 3-effort <think> (off / low / medium) + Tool-Call + Vision token encoding for MP-02.

Uses existing atomic special token IDs in menro-tok v0 (zero tokenizer retraining needed!):
  0: <|endoftext|>
  1: <|pad|>
  2: <|im_start|>
  3: <|im_end|>
  4: <think>
  5: </think>
  9: <|tool|>           (tool response role)
 10: <|reserved_0|>     (<|vision_start|>)
 11: <|reserved_1|>     (<|image_pad|> — replaced by projected SigLIP2 patch embeddings)
 12: <|reserved_2|>     (<|vision_end|>)
 13: <|reserved_3|>     (<|tool_call|>)
 14: <|reserved_4|>     (<|/tool_call|>)

Thinking effort format inside every assistant turn:
  - effort="off":    <|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>
  - effort="low":    <|im_start|>assistant\n<think>low\n{reasoning}\n</think>\n\n{content}<|im_end|>
  - effort="medium": <|im_start|>assistant\n<think>medium\n{reasoning}\n</think>\n\n{content}<|im_end|>

Tool call inside assistant content (optional `tool_calls` list on assistant message):
  <|tool_call|>{"name": "read_file", "arguments": {"path": "main.c"}}<|/tool_call|>
"""
from __future__ import annotations

import json

SPECIAL_MAP = {
    "eos": "<|endoftext|>",
    "pad": "<|pad|>",
    "im_start": "<|im_start|>",
    "im_end": "<|im_end|>",
    "think_start": "<think>",
    "think_end": "</think>",
    "tool_role": "<|tool|>",
    "vision_start": "<|reserved_0|>",
    "image_pad": "<|reserved_1|>",
    "vision_end": "<|reserved_2|>",
    "tool_call_start": "<|reserved_3|>",
    "tool_call_end": "<|reserved_4|>",
}

VALID_EFFORTS = ("off", "low", "medium")
DEFAULT_IMAGE_TOKENS = 144  # google/siglip2-base-patch16-384 with 2x2 pixel shuffle (24x24 -> 12x12)


def special_ids(tok) -> dict[str, int]:
    ids = {k: tok.token_to_id(v) for k, v in SPECIAL_MAP.items()}
    # Back-compat keys too
    ids["<|endoftext|>"] = ids["eos"]
    ids["<|pad|>"] = ids["pad"]
    ids["<|im_start|>"] = ids["im_start"]
    ids["<|im_end|>"] = ids["im_end"]
    ids["<think>"] = ids["think_start"]
    ids["</think>"] = ids["think_end"]
    missing = [k for k, v in ids.items() if v is None]
    if missing:
        raise ValueError(f"Tokenizer missing required special tokens: {missing}")
    return ids


def _encode_plain(tok, text: str) -> list[int]:
    """Encode untrusted text with literal special-token strings treated as ordinary text."""
    prev = tok.encode_special_tokens
    tok.encode_special_tokens = True
    try:
        return tok.encode(text, add_special_tokens=False).ids
    finally:
        tok.encode_special_tokens = prev


def infer_effort(msg: dict) -> str:
    eff = msg.get("effort")
    if eff in VALID_EFFORTS:
        return eff
    r = (msg.get("reasoning") or "").strip()
    if not r:
        return "off"
    return "medium" if len(r) > 700 else "low"


def encode_conversation(
    tok,
    messages: list[dict],
    add_generation_prompt: bool = False,
    effort: str = "low",
    enable_thinking: bool | None = None,
    append_eos: bool = False,
    image_tokens: int = DEFAULT_IMAGE_TOKENS,
) -> tuple[list[int], list[int]]:
    """Return (token_ids, assistant_loss_mask) for a ChatML conversation with 3 thinking efforts, tools, and vision."""
    if enable_thinking is not None:
        effort = "low" if (enable_thinking and effort == "off") else ("off" if not enable_thinking else effort)
    if effort not in VALID_EFFORTS:
        raise ValueError(f"effort must be one of {VALID_EFFORTS}, got {effort!r}")

    sp = special_ids(tok)
    nl = _encode_plain(tok, "\n")
    nl2 = _encode_plain(tok, "\n\n")

    ids: list[int] = []
    mask: list[int] = []

    def add(chunk: list[int], sup: int) -> None:
        ids.extend(chunk)
        mask.extend([sup] * len(chunk))

    for msg in messages:
        role = msg["role"]
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning") or "").strip()
        tool_calls = msg.get("tool_calls") or []
        n_images = int(msg.get("num_images", 1 if msg.get("image") else 0))

        if role in ("system", "user"):
            add([sp["im_start"]] + _encode_plain(tok, f"{role}\n"), 0)
            for _ in range(n_images):
                add([sp["vision_start"]] + [sp["image_pad"]] * image_tokens + [sp["vision_end"]] + nl, 0)
            add(_encode_plain(tok, content) + [sp["im_end"]] + nl, 0)
        elif role == "tool":
            add([sp["im_start"], sp["tool_role"]] + nl + _encode_plain(tok, content) + [sp["im_end"]] + nl, 0)
        elif role == "assistant":
            m_eff = infer_effort(msg)
            add([sp["im_start"]] + _encode_plain(tok, "assistant\n"), 0)
            turn: list[int] = []
            if m_eff == "off" or not reasoning:
                turn += [sp["think_start"]] + nl2 + [sp["think_end"]] + nl2
            else:
                turn += (
                    [sp["think_start"]]
                    + _encode_plain(tok, f"{m_eff}\n")
                    + _encode_plain(tok, reasoning)
                    + nl
                    + [sp["think_end"]]
                    + nl2
                )
            if content:
                turn += _encode_plain(tok, content)
            for tc in tool_calls:
                if content or tc is not tool_calls[0]:
                    turn += nl
                payload = json.dumps({"name": tc["name"], "arguments": tc.get("arguments", {})}, ensure_ascii=False)
                turn += [sp["tool_call_start"]] + _encode_plain(tok, payload) + [sp["tool_call_end"]]
            turn += [sp["im_end"]]
            add(turn, 1)
            add(nl, 0)
        else:
            raise ValueError(f"Unsupported role: {role!r}")

    if add_generation_prompt:
        add([sp["im_start"]] + _encode_plain(tok, "assistant\n"), 0)
        if effort == "off":
            add([sp["think_start"]] + nl2 + [sp["think_end"]] + nl2, 0)
        else:
            add([sp["think_start"]] + _encode_plain(tok, f"{effort}\n"), 0)

    if append_eos:
        add([sp["eos"]], 0)

    return ids, mask


def parse_tool_calls(text: str) -> list[dict]:
    """Extract tool calls delimited by <|tool_call|>...<|/tool_call|> from decoded assistant output."""
    calls = []
    start_tag, end_tag = "<|tool_call|>", "<|/tool_call|>"
    pos = 0
    while True:
        s = text.find(start_tag, pos)
        if s == -1:
            break
        e = text.find(end_tag, s + len(start_tag))
        if e == -1:
            break
        raw = text[s + len(start_tag) : e].strip()
        pos = e + len(end_tag)
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                calls.append({"name": obj["name"], "arguments": obj.get("arguments") or {}})
        except json.JSONDecodeError:
            calls.append({"name": "__invalid_json__", "arguments": {"raw": raw}})
    return calls


def decode_tokens_readable(tok, token_ids: list[int]) -> str:
    """Decode model output preserving semantic tags for <think>, </think>, <|tool_call|>, <|/tool_call|>."""
    sp = special_ids(tok)
    rev = {
        sp["think_start"]: "<think>",
        sp["think_end"]: "</think>",
        sp["tool_call_start"]: "<|tool_call|>",
        sp["tool_call_end"]: "<|/tool_call|>",
        sp["vision_start"]: "<|vision_start|>",
        sp["vision_end"]: "<|vision_end|>",
    }
    out = []
    buf: list[int] = []
    for tid in token_ids:
        if tid in rev:
            if buf:
                out.append(tok.decode(buf, skip_special_tokens=False))
                buf = []
            out.append(rev[tid])
        elif tid in (sp["im_end"], sp["eos"]):
            break
        else:
            buf.append(tid)
    if buf:
        out.append(tok.decode(buf, skip_special_tokens=False))
    return "".join(out)


def stream_reply(
    model,
    tok,
    messages: list[dict],
    device,
    effort: str = "low",
    enable_thinking: bool | None = None,
    max_new: int = 256,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.08,
    image_embeds=None,
):
    import torch

    if enable_thinking is not None:
        effort = "low" if (enable_thinking and effort == "off") else ("off" if not enable_thinking else effort)
    sp = special_ids(tok)
    prompt_ids, _ = encode_conversation(tok, messages, add_generation_prompt=True, effort=effort)
    idx = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    stops = {sp["im_end"], sp["eos"]}
    rev = {
        sp["think_start"]: "<think>",
        sp["think_end"]: "</think>",
        sp["tool_call_start"]: "<|tool_call|>",
        sp["tool_call_end"]: "<|/tool_call|>",
    }
    if effort != "off":
        yield f"<think>{effort}\n"
    for tid in model.generate(
        idx,
        max_new_tokens=max_new,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        stop_ids=stops,
        repetition_penalty=repetition_penalty,
        image_embeds=image_embeds,
        image_pad_id=sp["image_pad"],
    ):
        if tid in stops:
            break
        if tid in rev:
            yield rev[tid]
        else:
            yield tok.decode([tid], skip_special_tokens=False)
