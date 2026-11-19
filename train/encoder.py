"""Bidirectional transformer encoder for PII token classification.

Same building blocks as the decoder (train/model.py): RoPE, RMSNorm, SwiGLU,
no biases in the trunk. Differences: no causal mask (every token attends to
every token, with a key-padding mask for batched training), untied input
embedding (there is no LM head), and a linear tagging head with bias
[N_LABELS, C] over the final RMSNorm output. Labels: train/tagging.py.

Export format FLE1 (docs/WEIGHT_FORMAT.md):

    python train/encoder.py export --ckpt runs/enc/best.pt --out weights/encoder.bin
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import sys
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import RMSNorm, SLMConfig, SwiGLU, apply_rope, rope_tables  # noqa: E402
from tagging import N_LABELS, TYPES  # noqa: E402

MAGIC = b"FLE1"
VERSION = 1
HEADER_BYTES = 256


@dataclass
class EncoderConfig:
    vocab_size: int = 4096
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 288
    block_size: int = 512
    ffn_hidden: int = 768
    n_labels: int = N_LABELS
    rope_theta: float = 10000.0
    rms_eps: float = 1e-5
    dropout: float = 0.0

    def as_slm(self) -> SLMConfig:
        return SLMConfig(vocab_size=self.vocab_size, n_layer=self.n_layer,
                         n_head=self.n_head, n_embd=self.n_embd,
                         block_size=self.block_size, ffn_hidden=self.ffn_hidden,
                         rope_theta=self.rope_theta, rms_eps=self.rms_eps,
                         dropout=self.dropout)


class BiSelfAttention(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.n_head, self.n_embd = cfg.n_head, cfg.n_embd
        self.head_dim = cfg.n_embd // cfg.n_head
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, key_mask):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        if key_mask is not None:   # [B, T] True = real token
            att = att.masked_fill(~key_mask[:, None, None, :], float("-inf"))
        att = F.softmax(att, dim=-1)
        if self.training and self.dropout > 0:
            att = F.dropout(att, self.dropout)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class EncBlock(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        s = cfg.as_slm()
        self.rms_1 = RMSNorm(cfg.n_embd, cfg.rms_eps)
        self.attn = BiSelfAttention(cfg)
        self.rms_2 = RMSNorm(cfg.n_embd, cfg.rms_eps)
        self.mlp = SwiGLU(s)

    def forward(self, x, cos, sin, key_mask):
        x = x + self.attn(self.rms_1(x), cos, sin, key_mask)
        return x + self.mlp(self.rms_2(x))


class Encoder(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.h = nn.ModuleList([EncBlock(cfg) for _ in range(cfg.n_layer)])
        self.rms_f = RMSNorm(cfg.n_embd, cfg.rms_eps)
        self.head = nn.Linear(cfg.n_embd, cfg.n_labels, bias=True)
        cos, sin = rope_tables(cfg.as_slm())
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, key_mask=None, labels=None, class_weight=None):
        """idx [B, T]; key_mask [B, T] bool; labels [B, T] with -100 = ignore.
        Returns (logits [B, T, N_LABELS], loss or None)."""
        B, T = idx.shape
        assert T <= self.cfg.block_size
        x = self.wte(idx)
        for blk in self.h:
            x = blk(x, self.rope_cos, self.rope_sin, key_mask)
        logits = self.head(self.rms_f(x))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)),
                                   labels.view(-1), ignore_index=-100,
                                   weight=class_weight)
        return logits, loss


# --------------------------------------------------------------- export ---

def tensor_order(model: Encoder):
    def arr(p):
        return np.ascontiguousarray(p.detach().cpu().float().numpy())
    yield "wte", arr(model.wte.weight)
    for i, b in enumerate(model.h):
        yield f"h.{i}.rms_1", arr(b.rms_1.weight)
        yield f"h.{i}.c_attn", arr(b.attn.c_attn.weight)
        yield f"h.{i}.c_proj", arr(b.attn.c_proj.weight)
        yield f"h.{i}.rms_2", arr(b.rms_2.weight)
        yield f"h.{i}.w_gate", arr(b.mlp.w_gate.weight)
        yield f"h.{i}.w_up", arr(b.mlp.w_up.weight)
        yield f"h.{i}.w_down", arr(b.mlp.w_down.weight)
    yield "rms_f", arr(model.rms_f.weight)
    yield "head.weight", arr(model.head.weight)
    yield "head.bias", arr(model.head.bias)


def expected_floats(c: EncoderConfig) -> int:
    C, H, V, L, NL = c.n_embd, c.ffn_hidden, c.vocab_size, c.n_layer, c.n_labels
    return V * C + L * (C + 3 * C * C + C * C + C + 3 * H * C) + C + NL * C + NL


def build_header(c: EncoderConfig) -> bytes:
    types = ",".join(TYPES).encode()
    head = struct.pack("<4siiiiiiiiff", MAGIC, VERSION, c.vocab_size, c.n_layer,
                       c.n_head, c.n_embd, c.block_size, c.ffn_hidden, c.n_labels,
                       float(c.rms_eps), float(c.rope_theta))
    assert len(head) == 44
    head += struct.pack("<i", len(types)) + types
    assert len(head) <= HEADER_BYTES
    return head + b"\x00" * (HEADER_BYTES - len(head))


def export(model: Encoder, path: str) -> int:
    n = 0
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(build_header(model.cfg))
        for _, a in tensor_order(model):
            f.write(a.tobytes(order="C"))
            n += a.size
    assert n == expected_floats(model.cfg), "FLE1 drift: export vs expected_floats"
    assert os.path.getsize(path) == HEADER_BYTES + 4 * n
    return n


def load_ckpt(path: str) -> Encoder:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = Encoder(EncoderConfig(**ck["config"]))
    m.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--out", default="weights/encoder.bin")
    args = ap.parse_args()
    m = load_ckpt(args.ckpt)
    n = export(m, args.out)
    print(f"exported {args.out}: {n:,} floats, config {asdict(m.cfg)}")


if __name__ == "__main__":
    main()
