"""Looped Menro decoder + optional SigLIP2 multimodal vision hooks.

Architecture (pre-norm RMSNorm, RoPE, GQA, QK-norm, SwiGLU, no biases, tied embeddings):
  - Supports BOTH flat models (n_loops=1, n_prelude=0, n_coda=0 -> 100% backward-compatible with ATOM!)
    AND recurrent-depth Looped Transformers (Ouro / Huginn style):
      prelude (n_prelude blocks) -> core (n_core blocks executed n_loops times) -> coda (n_coda blocks).
  - Each loop iteration k receives:
      * a learned per-loop step embedding (loop_emb[k])
      * a learned gated residual injection of the prelude output (h_pre) so the recurrent state stays anchored to inputs.
  - KV-cache in generate() maintains one cache slot per effective layer (n_prelude + n_core * n_loops + n_coda),
    identical in structure to a standard deep Transformer.
  - Optional multimodal vision injection: pass vision_embeds ([B, T, d] or packed image embeddings + image_mask [B, T])
    into hidden() to replace <|image_pad|> token embeddings with projected SigLIP2 patch features!
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, fields

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MenroConfig:
    vocab_size: int = 65536
    d_model: int = 1536
    n_layers: int = 16           # total unique blocks (= n_prelude + n_core + n_coda when looped)
    n_prelude: int = 0           # input blocks run once before core loop (0 for flat models)
    n_core: int = 0              # recurrent core blocks (0 => flat: all n_layers run once)
    n_coda: int = 0              # output blocks run once after core loop
    n_loops: int = 1             # number of recurrent passes through core blocks (1 => flat)
    n_heads: int = 12
    n_kv_heads: int = 2
    ffn_dim: int = 4096
    context: int = 4096          # longest sequence the RoPE table covers
    rope_theta: float = 500000.0
    rope_scaling: float = 1.0      # YaRN factor (context / rope_original); 1.0 = plain RoPE
    rope_original: int = 2048      # context the RoPE frequencies were trained at before YaRN scaling
    norm_eps: float = 1e-5
    qk_norm: bool = True
    tie_embeddings: bool = True
    vision_dim: int = 0          # >0 enables built-in pixel-shuffle vision projector (e.g. 768 for siglip2-base-patch16-384)
    vision_pixel_shuffle: int = 2
    arch: str = "menro-loop"

    def __post_init__(self):
        if self.n_loops > 1 or self.n_core > 0:
            if self.n_core == 0:
                self.n_core = self.n_layers - self.n_prelude - self.n_coda
            expected = self.n_prelude + self.n_core + self.n_coda
            if expected != self.n_layers:
                raise ValueError(f"n_prelude({self.n_prelude}) + n_core({self.n_core}) + n_coda({self.n_coda}) != n_layers({self.n_layers})")
        else:
            self.n_prelude = 0
            self.n_core = self.n_layers
            self.n_coda = 0
            self.n_loops = 1

    @classmethod
    def from_dict(cls, d: dict) -> "MenroConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    @property
    def is_looped(self) -> bool:
        return self.n_loops > 1

    @property
    def effective_layers(self) -> int:
        return self.n_prelude + self.n_core * self.n_loops + self.n_coda

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def counts(self) -> dict:
        d, hd = self.d_model, self.head_dim
        attn = 2 * d * d + 2 * d * self.n_kv_heads * hd
        layer = attn + 3 * d * self.ffn_dim + 2 * d + (2 * hd if self.qk_norm else 0)
        emb = self.vocab_size * d
        loop_extra = (self.n_loops * d + self.n_loops * d) if self.is_looped else 0
        proj = 0
        if self.vision_dim > 0:
            in_dim = self.vision_dim * (self.vision_pixel_shuffle ** 2)
            proj = in_dim * d + d * d + 2 * d
        body = self.n_layers * layer + d + loop_extra + proj
        return {
            "embedding": emb,
            "body": body,
            "vision_projector": proj,
            "total": body + emb * (1 if self.tie_embeddings else 2),
            "unique_layers": self.n_layers,
            "effective_layers": self.effective_layers,
        }

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


def build_rope(seq_len: int, head_dim: int, theta: float, device=None, scaling: float = 1.0, original: int = 2048):
    """RoPE table. With scaling > 1: YaRN (NTK-by-parts, alpha=1, beta=32) + attention temperature 0.1*ln(s)+1."""
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    mscale = 1.0
    if scaling > 1.0:
        rotations = original * inv / (2 * math.pi)            # turns each dim makes within the original context
        keep = ((rotations - 1.0) / (32.0 - 1.0)).clamp(0.0, 1.0)   # 1 = high frequency, kept; 0 = interpolated
        inv = inv / scaling * (1.0 - keep) + inv * keep
        mscale = 0.1 * math.log(scaling) + 1.0
    freqs = torch.outer(torch.arange(seq_len, device=device, dtype=torch.float32), inv)
    return freqs.cos() * mscale, freqs.sin() * mscale  # [T, hd/2]


def apply_rope(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    cos, sin = cos[None, None].to(x.dtype), sin[None, None].to(x.dtype)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class Attention(nn.Module):
    def __init__(self, c: MenroConfig):
        super().__init__()
        self.c = c
        hd = c.head_dim
        self.wq = nn.Linear(c.d_model, c.n_heads * hd, bias=False)
        self.wk = nn.Linear(c.d_model, c.n_kv_heads * hd, bias=False)
        self.wv = nn.Linear(c.d_model, c.n_kv_heads * hd, bias=False)
        self.wo = nn.Linear(c.n_heads * hd, c.d_model, bias=False)
        if c.qk_norm:
            self.q_norm = RMSNorm(hd, c.norm_eps)
            self.k_norm = RMSNorm(hd, c.norm_eps)

    def qkv(self, x, cos, sin):
        B, T, _ = x.shape
        c, hd = self.c, self.c.head_dim
        q = self.wq(x).view(B, T, c.n_heads, hd).transpose(1, 2)
        k = self.wk(x).view(B, T, c.n_kv_heads, hd).transpose(1, 2)
        v = self.wv(x).view(B, T, c.n_kv_heads, hd).transpose(1, 2)
        if c.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    def attend(self, q, k, v, causal: bool):
        B, _, T, hd = q.shape
        c = self.c
        if getattr(self, "native_gqa", False):
            y = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)
            return self.wo(y.transpose(1, 2).reshape(B, T, c.n_heads * hd))
        if c.n_kv_heads != c.n_heads:
            rep = c.n_heads // c.n_kv_heads
            S = k.shape[2]
            k = k[:, :, None].expand(B, c.n_kv_heads, rep, S, hd).reshape(B, c.n_heads, S, hd)
            v = v[:, :, None].expand(B, c.n_kv_heads, rep, S, hd).reshape(B, c.n_heads, S, hd)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return self.wo(y.transpose(1, 2).reshape(B, T, c.n_heads * hd))

    def forward(self, x, cos, sin):
        q, k, v = self.qkv(x, cos, sin)
        return self.attend(q, k, v, causal=True)


class MLP(nn.Module):
    def __init__(self, c: MenroConfig):
        super().__init__()
        self.gate_up = nn.Linear(c.d_model, 2 * c.ffn_dim, bias=False)
        self.down = nn.Linear(c.ffn_dim, c.d_model, bias=False)

    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class Block(nn.Module):
    def __init__(self, c: MenroConfig):
        super().__init__()
        self.attn_norm = RMSNorm(c.d_model, c.norm_eps)
        self.attn = Attention(c)
        self.mlp_norm = RMSNorm(c.d_model, c.norm_eps)
        self.mlp = MLP(c)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        return x + self.mlp(self.mlp_norm(x))


class VisionProjector(nn.Module):
    """2x2 spatial pixel-shuffle + 2-layer GELU MLP projecting SigLIP2 patch grids into Menro d_model.

    For google/siglip2-base-patch16-384 (24x24 = 576 patches, dim=768):
      pixel_shuffle=2 -> 12x12 = 144 visual tokens of dim 3072 -> projected to [B, 144, d_model].
    """

    def __init__(self, vision_dim: int, d_model: int, shuffle: int = 2):
        super().__init__()
        self.shuffle = shuffle
        in_dim = vision_dim * (shuffle ** 2)
        self.norm = RMSNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, d_model, bias=False)
        self.fc2 = nn.Linear(d_model, d_model, bias=False)

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        # patch_tokens: [N_img, H*W, vision_dim] where H=W (e.g. 24x24=576)
        B, L, C = patch_tokens.shape
        s = self.shuffle
        if s > 1:
            g = int(math.isqrt(L))
            if g * g != L or g % s != 0:
                raise ValueError(f"Expected square patch grid divisible by {s}, got L={L}")
            x = patch_tokens.view(B, g // s, s, g // s, s, C)
            x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, (g // s) * (g // s), s * s * C)
        else:
            x = patch_tokens
        return self.fc2(F.gelu(self.fc1(self.norm(x))))


class Menro(nn.Module):
    def __init__(self, c: MenroConfig):
        super().__init__()
        self.c = c
        self.checkpoint_blocks = 0
        self.activation_dtype = None
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        if c.is_looped:
            # Learned per-loop step embedding + gated input anchor (initialized gently so loop 1 starts clean)
            self.loop_emb = nn.Parameter(torch.zeros(c.n_loops, c.d_model))
            self.loop_gate = nn.Parameter(torch.full((c.n_loops, c.d_model), 0.1))
        else:
            self.loop_emb = None
            self.loop_gate = None
        self.vision_proj = VisionProjector(c.vision_dim, c.d_model, c.vision_pixel_shuffle) if c.vision_dim > 0 else None
        self.final_norm = RMSNorm(c.d_model, c.norm_eps)
        self.lm_head = None if c.tie_embeddings else nn.Linear(c.d_model, c.vocab_size, bias=False)
        cos, sin = build_rope(c.context, c.head_dim, c.rope_theta, scaling=c.rope_scaling, original=c.rope_original)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        if c.is_looped:
            nn.init.normal_(self.loop_emb, 0.0, 0.01)
            nn.init.constant_(self.loop_gate, 0.1)
        scale_depth = max(1, c.effective_layers)
        for n, p in self.named_parameters():
            if n.endswith("wo.weight") or n.endswith("down.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * scale_depth))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    @property
    def out_weight(self):
        return self.tok_emb.weight if self.lm_head is None else self.lm_head.weight

    def _run_layers(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        c = self.c
        if not c.is_looped:
            for i in range(c.n_layers):
                x = self._run_block(i, x, cos, sin)
            return x
        pre_end = c.n_prelude
        core_end = pre_end + c.n_core
        for i in range(pre_end):
            x = self._run_block(i, x, cos, sin)
        h_anchor = x
        for k in range(c.n_loops):
            if k > 0:
                x = x + self.loop_gate[k].to(x.dtype) * h_anchor
            x = x + self.loop_emb[k].to(x.dtype)
            for i in range(pre_end, core_end):
                x = self._run_block(i, x, cos, sin)
        for i in range(core_end, c.n_layers):
            x = self._run_block(i, x, cos, sin)
        return x

    def _run_block(self, i, x, cos, sin):
        block = self.blocks[i]
        if self.training and i < self.checkpoint_blocks:
            from torch.utils.checkpoint import checkpoint

            return checkpoint(block, x, cos, sin, use_reentrant=False, preserve_rng_state=False)
        return block(x, cos, sin)

    def embed_inputs(self, idx: torch.Tensor, image_embeds: torch.Tensor | None = None, image_pad_id: int = 11) -> torch.Tensor:
        x = self.tok_emb(idx)
        if image_embeds is not None:
            mask = idx == image_pad_id
            flat_img = image_embeds.reshape(-1, x.shape[-1]).to(x.dtype)
            n_slots = int(mask.sum().item())
            if n_slots != flat_img.shape[0]:
                raise ValueError(f"image_pad slots ({n_slots}) != projected visual tokens ({flat_img.shape[0]})")
            x = x.clone()
            x[mask] = flat_img
        return x

    def hidden(self, idx: torch.Tensor, image_embeds: torch.Tensor | None = None, image_pad_id: int = 11) -> torch.Tensor:
        """Final (normed) hidden states [B, T, d]; the trainer applies fused output + loss on top."""
        T = idx.shape[1]
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        x = self.embed_inputs(idx, image_embeds=image_embeds, image_pad_id=image_pad_id)
        if self.activation_dtype is not None:
            x = x.to(self.activation_dtype)
        x = self._run_layers(x, cos, sin)
        return self.final_norm(x)

    def forward(self, idx: torch.Tensor, image_embeds: torch.Tensor | None = None, image_pad_id: int = 11) -> torch.Tensor:
        h = self.hidden(idx, image_embeds=image_embeds, image_pad_id=image_pad_id)
        return (h @ self.out_weight.to(h.dtype).t()).float()

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens=128,
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        stop_ids=(),
        repetition_penalty=1.0,
        image_embeds=None,
        image_pad_id: int = 11,
    ):
        """KV-cached sampling for one prompt idx [1, T] (supports both flat and looped Menro + optional image_embeds)."""
        self.eval()
        c = self.c
        idx = idx[:, -(c.context - 1):]
        caches: list = [None] * c.effective_layers
        seen = set(idx[0].tolist())

        def run_block(slot: int, blk: Block, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, T: int) -> torch.Tensor:
            q, k, v = blk.attn.qkv(blk.attn_norm(x), cos, sin)
            if caches[slot] is not None:
                k, v = torch.cat([caches[slot][0], k], 2), torch.cat([caches[slot][1], v], 2)
            caches[slot] = (k, v)
            x = x + blk.attn.attend(q, k, v, causal=T > 1)
            return x + blk.mlp(blk.mlp_norm(x))

        def step(ids, pos, img_emb=None):
            T = ids.shape[1]
            cos, sin = self.rope_cos[pos : pos + T], self.rope_sin[pos : pos + T]
            x = self.embed_inputs(ids, image_embeds=img_emb, image_pad_id=image_pad_id)
            slot = 0
            if not c.is_looped:
                for blk in self.blocks:
                    x = run_block(slot, blk, x, cos, sin, T); slot += 1
            else:
                pre_end = c.n_prelude
                core_end = pre_end + c.n_core
                for i in range(pre_end):
                    x = run_block(slot, self.blocks[i], x, cos, sin, T); slot += 1
                h_anchor = x
                for k_loop in range(c.n_loops):
                    if k_loop > 0:
                        x = x + self.loop_gate[k_loop].to(x.dtype) * h_anchor
                    x = x + self.loop_emb[k_loop].to(x.dtype)
                    for i in range(pre_end, core_end):
                        x = run_block(slot, self.blocks[i], x, cos, sin, T); slot += 1
                for i in range(core_end, c.n_layers):
                    x = run_block(slot, self.blocks[i], x, cos, sin, T); slot += 1
            return (self.final_norm(x[:, -1]) @ self.out_weight.to(x.dtype).t()).float()[0]

        logits = step(idx, 0, img_emb=image_embeds)
        pos = idx.shape[1]
        for _ in range(max_new_tokens):
            if pos >= c.context:
                break
            lg = logits.clone()
            if repetition_penalty != 1.0 and seen:
                ids_t = torch.tensor(sorted(seen), device=lg.device)
                v = lg[ids_t]
                lg[ids_t] = torch.where(v > 0, v / repetition_penalty, v * repetition_penalty)
            if temperature <= 0:
                nxt = int(lg.argmax())
            else:
                lg = lg / temperature
                if top_k:
                    kth = torch.topk(lg, min(top_k, lg.numel())).values[-1]
                    lg[lg < kth] = -float("inf")
                probs = F.softmax(lg, dim=-1)
                if top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True)
                    sp[sp.cumsum(-1) - sp > top_p] = 0
                    probs = torch.zeros_like(probs).scatter_(0, si, sp)
                    probs = probs / probs.sum()
                nxt = int(torch.multinomial(probs, 1))
            yield nxt
            if nxt in stop_ids:
                break
            seen.add(nxt)
            logits = step(torch.tensor([[nxt]], device=idx.device), pos)
            pos += 1
