"""Faster token-by-token generation for one text sequence.

Same model and the same maths as Menro.generate, with less work per token:

- Prompt reuse. The keys and values of the previous call stay in memory, so the part of the new prompt that is
  unchanged (the system prompt, earlier turns) is not computed again.
- A cache that grows in blocks. Menro.generate copies every cached key and value for each new token.
- Grouped attention. Heads that share a key/value head attend together, so the cache is not repeated per head.
- Matrix-vector products on the CPU. One new token is a single row; PyTorch's linear layer runs it as a general
  matrix product, which reads the weights several times over.
- Sampling on the few top-k candidates instead of the whole vocabulary.

Call it inside torch.inference_mode(). One Decoder serves one sequence at a time.
"""

from __future__ import annotations

import ctypes
import os

import torch
import torch.nn.functional as F

_blas = None


def _blas_controls():
    """The thread setting of every OpenBLAS copy PyTorch loaded into this process (Linux). PyTorch builds that use
    OpenBLAS with its own thread pool ignore torch.set_num_threads, and its default of one thread per core can
    be many times slower for token-by-token work than one or two threads."""
    global _blas
    if _blas is None:
        _blas = []
        try:
            with open('/proc/self/maps') as stream:
                paths = {line.split(maxsplit=5)[-1].strip() for line in stream if 'openblas' in line.lower()}
        except OSError:
            paths = set()
        for path in sorted(paths):
            try:
                control = ctypes.CDLL(path).openblas_set_num_threads
            except (OSError, AttributeError):
                continue
            control.argtypes, control.restype = [ctypes.c_int], None
            _blas.append(control)
    return _blas


def set_threads(count: int):
    torch.set_num_threads(count)
    for control in _blas_controls():
        control(count)


class NumericFault(ArithmeticError):
    """The network produced values that are not finite (a 16-bit format overflowed)."""


def physical_cores() -> int:
    try:
        import psutil
        found = psutil.cpu_count(logical=False)
        if found:
            return found
    except ImportError:
        pass
    try:
        groups = set()
        for cpu in os.sched_getaffinity(0):
            with open(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list') as stream:
                groups.add(stream.read().strip())
        if groups:
            return len(groups)
    except (OSError, AttributeError):
        pass
    return os.cpu_count() or 1


def prepare(network):
    """Give bias-free linear layers the single-row CPU path. Other inputs and devices are unchanged."""
    def patch(layer):
        def forward(x):
            weight = layer.weight
            if (x.device.type == 'cpu' and weight.dtype == torch.float32 and x.dtype == torch.float32
                    and x.numel() == x.shape[-1]):
                return torch.mv(weight, x.reshape(-1)).view(*x.shape[:-1], weight.shape[0])
            return F.linear(x, weight)
        layer.forward = forward

    for module in network.modules():
        if isinstance(module, torch.nn.Linear) and module.bias is None:
            patch(module)


class Decoder:
    SPARE = 512                     # cache positions added at a time
    PIECES = {'cpu': (256, 256), 'cuda': (8192, 1024)}      # prompt tokens read at once: at the start, and after a part that is known

    def __init__(self, network):
        self.net = network
        self.c = network.c
        self.prompt_threads = None  # CPU threads for reading a prompt (many rows: more threads help)
        self.decode_threads = None  # CPU threads for writing tokens (one row: limited by memory speed)
        self.reused = 0             # prompt tokens taken from the cache in the last call
        self.reset()

    def reset(self):
        self.keys, self.values, self.ids = [], [], []

    def _store(self, slot, k, v, at):
        end = at + k.shape[2]
        if slot == len(self.keys):
            size = min(self.c.context, end + self.SPARE)
            self.keys.append(k.new_empty(1, k.shape[1], size, k.shape[3]))
            self.values.append(v.new_empty(1, v.shape[1], size, v.shape[3]))
        elif end > self.keys[slot].shape[2]:
            size = min(self.c.context, max(end + self.SPARE, self.keys[slot].shape[2] * 2))
            for store in (self.keys, self.values):
                grown = store[slot].new_empty(1, store[slot].shape[1], size, store[slot].shape[3])
                grown[:, :, :at] = store[slot][:, :, :at]
                store[slot] = grown
        self.keys[slot][:, :, at:end] = k
        self.values[slot][:, :, at:end] = v
        return self.keys[slot][:, :, :end], self.values[slot][:, :, :end]

    def _block(self, slot, block, x, cos, sin, at):
        c = self.c
        tokens = x.shape[1]
        q, k, v = block.attn.qkv(block.attn_norm(x), cos, sin)
        keys, values = self._store(slot, k, v, at)
        if tokens > 1 and at == 0:
            y = block.attn.attend(q, keys, values, causal=True)
        else:
            heads, groups, width = c.n_heads, c.n_kv_heads, c.head_dim
            share = heads // groups
            grouped = q.reshape(1, groups, share * tokens, width)   # heads sharing a key/value head, side by side
            if tokens == 1:
                y = F.scaled_dot_product_attention(grouped, keys, values)
            else:                                                   # new tokens after a reused prompt
                mask = torch.ones(tokens, keys.shape[2], dtype=torch.bool, device=q.device).tril(diagonal=at)
                y = F.scaled_dot_product_attention(grouped, keys, values, attn_mask=mask.repeat(share, 1))
            y = block.attn.wo(y.reshape(1, heads, tokens, width).transpose(1, 2).reshape(1, tokens, heads * width))
        x = x + y
        return x + block.mlp(block.mlp_norm(x))

    def _step(self, ids, at):
        """Run tokens `ids` [1, T] at positions at..at+T-1 and return the logits after the last one."""
        net, c = self.net, self.c
        tokens = ids.shape[1]
        cos, sin = net.rope_cos[at:at + tokens], net.rope_sin[at:at + tokens]
        x = net.embed_inputs(ids)
        slot = 0
        if not c.is_looped:
            for block in net.blocks:
                x = self._block(slot, block, x, cos, sin, at)
                slot += 1
        else:
            prelude, core = c.n_prelude, c.n_prelude + c.n_core
            for index in range(prelude):
                x = self._block(slot, net.blocks[index], x, cos, sin, at)
                slot += 1
            anchor = x
            for loop in range(c.n_loops):
                if loop > 0:
                    x = x + net.loop_gate[loop].to(x.dtype) * anchor
                x = x + net.loop_emb[loop].to(x.dtype)
                for index in range(prelude, core):
                    x = self._block(slot, net.blocks[index], x, cos, sin, at)
                    slot += 1
            for index in range(core, c.n_layers):
                x = self._block(slot, net.blocks[index], x, cos, sin, at)
                slot += 1
        hidden = net.final_norm(x[:, -1])
        weight = net.out_weight.to(hidden.dtype)
        if hidden.device.type == 'cpu' and hidden.dtype == torch.float32:
            return torch.mv(weight, hidden[0])
        return (hidden @ weight.t()).float()[0]

    @staticmethod
    def _pick(logits, temperature, top_k, top_p):
        if temperature <= 0:
            values, tokens = torch.topk(logits, 1)
        elif top_k:
            values, tokens = torch.topk(logits, min(top_k, logits.numel()))     # highest first
        else:
            values, tokens = torch.sort(logits, descending=True)
        values, tokens = values.float().cpu(), tokens.cpu()
        if not bool(torch.isfinite(values[0])):         # a NaN sorts first, so one look at the top value is enough
            raise NumericFault('The model produced values that are not finite.')
        if temperature <= 0:
            return int(tokens[0])
        probs = F.softmax(values / temperature, dim=-1)
        if top_p < 1.0:
            probs[probs.cumsum(-1) - probs > top_p] = 0
        return int(tokens[torch.multinomial(probs, 1)])

    def generate(self, ids, max_new_tokens=128, temperature=0.8, top_k=50, top_p=0.95, stop_ids=(), banned=(), pause=None,
                 avoid=None):
        """Yield new tokens for the prompt `ids` (a list of token ids). Tokens in `banned` are never written.
        avoid: (n, token ids, cost) never writes n tokens in a row that are in those ids or were just written, and makes
        every token in `cost` less likely by that much for each time it was used (up to three times).
        A long prompt is read in pieces, and `pause` is called between them and may raise: a CPU needs many seconds for it,
        and on a GPU new text after a reused prompt needs a mask, which for 14,000 tokens at once took 5 GB."""
        net, c = self.net, self.c
        net.eval()
        device = net.rope_cos.device
        ruled_out = torch.tensor(sorted(banned), device=device) if banned else None
        cpu = device.type == 'cpu'
        follows, recent = {}, []
        if avoid:
            size, seen, cost = avoid
            used = {}
            for token in seen:
                if token in cost:
                    used[token] = min(3, used.get(token, 0) + 1)
            for i in range(len(seen) - size + 1):
                follows.setdefault(tuple(seen[i:i + size - 1]), set()).add(seen[i + size - 1])
        ids = list(ids)
        if len(ids) > c.context - 1:
            ids = ids[-(c.context - 1):]
            self.reset()
        keep = 0
        if self.keys:
            limit = min(len(ids) - 1, len(self.ids))        # at least the last prompt token is run again
            while keep < limit and ids[keep] == self.ids[keep]:
                keep += 1
        del self.ids[keep:]
        self.reused = keep
        try:
            if cpu and self.prompt_threads:
                set_threads(self.prompt_threads)
            pieces = self.PIECES.get(device.type, (len(ids), len(ids)))
            while len(ids) - keep > (size := pieces[keep > 0]):
                self._step(torch.tensor([ids[keep:keep + size]], device=device), keep)
                keep += size
                if pause:
                    pause()
            logits = self._step(torch.tensor([ids[keep:]], device=device), keep)
            self.ids = ids
            if cpu and self.decode_threads:
                set_threads(self.decode_threads)
            at = len(ids)
            for _ in range(max_new_tokens):
                if at >= c.context:
                    break
                if ruled_out is not None:
                    logits = logits.index_fill(0, ruled_out, float('-inf'))
                if avoid:
                    if used:
                        logits = logits.index_add(0, torch.tensor(list(used), device=device), torch.tensor(
                            [-cost[token] * times for token, times in used.items()], device=device, dtype=logits.dtype))
                    last = tuple(recent[1 - size:])
                    if last in follows:
                        logits = logits.index_fill(0, torch.tensor(sorted(follows[last]), device=device), float('-inf'))
                token = self._pick(logits, temperature, top_k, top_p)
                if avoid:
                    if len(recent) >= size - 1:
                        follows.setdefault(tuple(recent[1 - size:]), set()).add(token)
                    recent.append(token)
                    if token in cost:
                        used[token] = min(3, used.get(token, 0) + 1)
                yield token
                if token in stop_ids:
                    break
                logits = self._step(torch.tensor([[token]], device=device), at)
                self.ids.append(token)
                at += 1
        except GeneratorExit:               # the caller stopped reading: the cache matches self.ids
            raise
        except BaseException:               # a step failed part-way: the cache can no longer be trusted
            self.reset()
            raise
