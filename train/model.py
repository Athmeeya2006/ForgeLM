"""Hand-written Llama-style decoder-only transformer (v2).

This is *our* architecture (the "from scratch" part). We use PyTorch tensors
and autograd, but every layer is written here explicitly so the C++ engine can
replicate the exact forward pass. Conventions are mirrored in
`docs/WEIGHT_FORMAT.md` (v2) and must stay in sync with the C++ loader.

v2 = the modern SLM recipe (v1 GPT-2 style lives in git history):
  - RoPE (rotary positions, half-split/rotate-half form) - no learned wpe
  - RMSNorm (no mean subtraction, no bias)
  - SwiGLU MLP: down( silu(gate(x)) * up(x) )
  - No biases anywhere; embeddings tied to lm_head

Parity-critical choices:
  - RoPE cos/sin tables computed in float32 from inv_freq = theta^(-2i/hd);
    identical loop in C++ (rope tables built at model load).
  - RMSNorm: x * rsqrt(mean(x^2) + eps) * w, biased mean over C.
  - SiLU is exact x*sigmoid(x) (F.silu), not an approximation.
  - Attention computed manually (no fused SDPA) so math order is explicit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SLMConfig:
    vocab_size: int = 4096
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    block_size: int = 512          # max context length (rope table size)
    ffn_hidden: int = 0            # 0 -> round(8C/3) up to a multiple of 64
    rope_theta: float = 10000.0
    rms_eps: float = 1e-5
    dropout: float = 0.0

    def __post_init__(self):
        if self.ffn_hidden == 0:
            h = (8 * self.n_embd) // 3
            self.ffn_hidden = ((h + 63) // 64) * 64
        assert self.n_embd % self.n_head == 0, "n_embd must be divisible by n_head"
        assert (self.n_embd // self.n_head) % 2 == 0, "head_dim must be even (rope)"


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # biased mean of squares over the channel dim, float32 math
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) \
                 * self.weight


def rope_tables(cfg: SLMConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin [block_size, head_dim/2] in float32. Mirrored in C++ at load."""
    hd = cfg.n_embd // cfg.n_head
    inv_freq = cfg.rope_theta ** (
        -torch.arange(0, hd, 2, dtype=torch.float32) / hd)      # [hd/2]
    t = torch.arange(cfg.block_size, dtype=torch.float32)        # [T]
    ang = torch.outer(t, inv_freq)                               # [T, hd/2]
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
               pos0: int = 0) -> torch.Tensor:
    """x: [B, nh, T, hd]; rotate pairs (x[i], x[i+hd/2]) by pos*inv_freq[i]."""
    B, nh, T, hd = x.shape
    half = hd // 2
    c = cos[pos0:pos0 + T].view(1, 1, T, half)
    s = sin[pos0:pos0 + T].view(1, 1, T, half)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: SLMConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.head_dim = cfg.n_embd // cfg.n_head
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size),
                             persistent=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor,
                sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.c_attn(x)                       # [B, T, 3C]
        q, k, v = qkv.split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # [B,nh,T,hd]
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class SwiGLU(nn.Module):
    def __init__(self, cfg: SLMConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.n_embd, cfg.ffn_hidden, bias=False)
        self.w_up = nn.Linear(cfg.n_embd, cfg.ffn_hidden, bias=False)
        self.w_down = nn.Linear(cfg.ffn_hidden, cfg.n_embd, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class Block(nn.Module):
    def __init__(self, cfg: SLMConfig):
        super().__init__()
        self.rms_1 = RMSNorm(cfg.n_embd, cfg.rms_eps)
        self.attn = CausalSelfAttention(cfg)
        self.rms_2 = RMSNorm(cfg.n_embd, cfg.rms_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.rms_1(x), cos, sin)   # pre-norm residual
        x = x + self.mlp(self.rms_2(x))
        return x


class SLM(nn.Module):
    def __init__(self, cfg: SLMConfig):
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),
            drop=nn.Dropout(cfg.dropout),
            h=nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
            rms_f=RMSNorm(cfg.n_embd, cfg.rms_eps),
        ))
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight tying

        cos, sin = rope_tables(cfg)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # scaled init for residual-writing projections
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = False) -> int:
        # wte is tied to lm_head so it is counted once; there is no wpe in v2.
        # non_embedding kept for interface compat; tied wte IS the lm_head, so
        # we always report the full count.
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, \
            f"sequence length {T} > block_size {self.cfg.block_size}"

        x = self.transformer.drop(self.transformer.wte(idx))   # [B, T, C]
        for block in self.transformer.h:
            x = block(x, self.rope_cos, self.rope_sin)
        x = self.transformer.rms_f(x)

        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1),
                ignore_index=-1)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 1.0, top_k: int | None = None,
                 stop_id: int | None = None) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.cfg.block_size \
                else idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if temperature == 0.0:
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            if stop_id is not None and int(idx_next[0, 0]) == stop_id:
                break
        return idx


# Backwards-compatible aliases (train/export/reference import these names).
GPT = SLM
GPTConfig = SLMConfig
