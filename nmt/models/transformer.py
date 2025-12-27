from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Literal, Tuple

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

PosEncoding = Literal["absolute", "relative"]
NormType = Literal["layernorm", "rmsnorm"]


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., D)
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return x * self.weight


def make_norm(norm: NormType, d_model: int):
    return nn.LayerNorm(d_model) if norm == "layernorm" else RMSNorm(d_model)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        T = x.size(1)
        return x + self.pe[:T].unsqueeze(0).to(x.dtype)


def _relative_position_bucket(relative_position: torch.Tensor, num_buckets: int = 32, max_distance: int = 128):
    """
    T5-style relative position bucketization.
    relative_position: (q_len, k_len) where values = memory_position - query_position
    returns: buckets in [0, num_buckets)
    """
    n = -relative_position  # T5 uses opposite sign convention
    result = torch.zeros_like(n)

    num_buckets //= 2
    is_small = n.abs() < num_buckets
    result = torch.where(is_small, n.abs(), result)

    # large positions
    n_large = n.abs()
    max_exact = num_buckets
    log_ratio = torch.log(n_large.float() / max_exact + 1e-6) / math.log(max_distance / max_exact)
    val = max_exact + (log_ratio * (num_buckets - 1)).long()
    val = torch.clamp(val, max=num_buckets * 2 - 1)

    result = torch.where(is_small, result, val)
    # sign: second half for negative
    result = torch.where(n < 0, result + num_buckets, result)
    return result


class RelativePositionBias(nn.Module):
    def __init__(self, num_heads: int, num_buckets: int = 32, max_distance: int = 128):
        super().__init__()
        self.num_heads = num_heads
        self.num_buckets = num_buckets
        self.max_distance = max_distance
        self.bias = nn.Embedding(num_buckets, num_heads)

    def forward(self, q_len: int, k_len: int, device: torch.device):
        context_pos = torch.arange(q_len, device=device)[:, None]
        memory_pos = torch.arange(k_len, device=device)[None, :]
        rel_pos = memory_pos - context_pos  # (q_len, k_len)
        buckets = _relative_position_bucket(rel_pos, num_buckets=self.num_buckets, max_distance=self.max_distance)
        # --- FIX: clamp bucket indices to valid range to avoid OOB in embedding ---
        buckets = buckets.to(torch.long)
        buckets = buckets.clamp(min=0, max=self.bias.num_embeddings - 1)
        values = self.bias(buckets)  # (q_len, k_len, H)

        return values.permute(2, 0, 1)  # (H, q_len, k_len)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, use_rel_bias: bool = False, rel_bias: Optional[RelativePositionBias] = None):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.Wo = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.use_rel_bias = use_rel_bias
        self.rel_bias = rel_bias

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        q: (B, Tq, D), k/v: (B, Tk, D)
        attn_mask:
          - padding mask for keys: (B, 1, 1, Tk) with True for keep
          - plus optional causal mask: (1, 1, Tq, Tk)
        """
        B, Tq, _ = q.shape
        Tk = k.size(1)
        qh = self.Wq(q).view(B, Tq, self.n_heads, self.d_head).transpose(1, 2)  # (B,H,Tq,Dh)
        kh = self.Wk(k).view(B, Tk, self.n_heads, self.d_head).transpose(1, 2)  # (B,H,Tk,Dh)
        vh = self.Wv(v).view(B, Tk, self.n_heads, self.d_head).transpose(1, 2)  # (B,H,Tk,Dh)

        scores = torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B,H,Tq,Tk)

        if self.use_rel_bias and self.rel_bias is not None:
            bias = self.rel_bias(Tq, Tk, device=q.device).unsqueeze(0)  # (1,H,Tq,Tk)
            scores = scores + bias

        if attn_mask is not None:
            # attn_mask True=keep, False=mask
            scores = scores.masked_fill(~attn_mask, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, vh)  # (B,H,Tq,Dh)
        out = out.transpose(1, 2).contiguous().view(B, Tq, self.d_model)
        return self.Wo(out)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return self.dropout(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float, norm: NormType, use_rel_bias: bool, rel_bias: Optional[RelativePositionBias]):
        super().__init__()
        self.norm1 = make_norm(norm, d_model)
        self.norm2 = make_norm(norm, d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout, use_rel_bias=use_rel_bias, rel_bias=rel_bias)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, src_keep: torch.Tensor) -> torch.Tensor:
        # src_keep: (B, S) True=keep
        attn_mask = src_keep[:, None, None, :]  # (B,1,1,S)
        x = x + self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), attn_mask=attn_mask)
        x = x + self.ff(self.norm2(x))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float, norm: NormType, use_rel_bias: bool, rel_bias_self: Optional[RelativePositionBias], rel_bias_cross: Optional[RelativePositionBias]):
        super().__init__()
        self.norm1 = make_norm(norm, d_model)
        self.norm2 = make_norm(norm, d_model)
        self.norm3 = make_norm(norm, d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout, use_rel_bias=use_rel_bias, rel_bias=rel_bias_self)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout, use_rel_bias=use_rel_bias, rel_bias=rel_bias_cross)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, tgt_keep: torch.Tensor, memory: torch.Tensor, src_keep: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        # masks
        causal = torch.tril(torch.ones((T, T), device=x.device, dtype=torch.bool))[None, None, :, :]  # (1,1,T,T)
        tgt_mask = tgt_keep[:, None, None, :]  # (B,1,1,T)
        self_mask = tgt_mask & causal  # (B,1,T,T)

        src_mask = src_keep[:, None, None, :]  # (B,1,1,S)

        nx = self.norm1(x)
        x = x + self.self_attn(nx, nx, nx, attn_mask=self_mask)

        nx = self.norm2(x)
        x = x + self.cross_attn(nx, memory, memory, attn_mask=src_mask)

        x = x + self.ff(self.norm3(x))
        return x


class TransformerNMT(nn.Module):
    def __init__(
        self,
        src_vocab: int,
        tgt_vocab: int,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 2048,
        dropout: float = 0.1,
        pos_encoding: PosEncoding = "absolute",
        norm: NormType = "layernorm",
        pad_id_src: int = 0,
        pad_id_tgt: int = 0,
    ):
        super().__init__()
        self.pad_id_src = pad_id_src
        self.pad_id_tgt = pad_id_tgt
        self.pos_encoding = pos_encoding
        self.use_rel_bias = (pos_encoding == "relative")

        self.src_emb = nn.Embedding(src_vocab, d_model, padding_idx=pad_id_src)
        self.tgt_emb = nn.Embedding(tgt_vocab, d_model, padding_idx=pad_id_tgt)

        self.pos = SinusoidalPositionalEncoding(d_model) if pos_encoding == "absolute" else None

        rel_bias_enc = RelativePositionBias(n_heads) if self.use_rel_bias else None
        rel_bias_dec_self = RelativePositionBias(n_heads) if self.use_rel_bias else None
        rel_bias_dec_cross = RelativePositionBias(n_heads) if self.use_rel_bias else None

        self.enc_layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout, norm, self.use_rel_bias, rel_bias_enc)
            for _ in range(n_layers)
        ])
        self.dec_layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout, norm, self.use_rel_bias, rel_bias_dec_self, rel_bias_dec_cross)
            for _ in range(n_layers)
        ])

        self.norm_enc = make_norm(norm, d_model)
        self.norm_dec = make_norm(norm, d_model)

        self.proj = nn.Linear(d_model, tgt_vocab, bias=False)
        self.dropout = nn.Dropout(dropout)

    def encode(self, src_ids: torch.Tensor, src_keep: torch.Tensor) -> torch.Tensor:
        x = self.dropout(self.src_emb(src_ids))
        if self.pos is not None:
            x = self.pos(x)
        for layer in self.enc_layers:
            x = layer(x, src_keep)
        return self.norm_enc(x)

    def decode(self, tgt_inp: torch.Tensor, tgt_keep: torch.Tensor, memory: torch.Tensor, src_keep: torch.Tensor) -> torch.Tensor:
        x = self.dropout(self.tgt_emb(tgt_inp))
        if self.pos is not None:
            x = self.pos(x)
        for layer in self.dec_layers:
            x = layer(x, tgt_keep, memory, src_keep)
        x = self.norm_dec(x)
        return self.proj(x)

    def forward(self, src_ids: torch.Tensor, src_keep: torch.Tensor, tgt_inp: torch.Tensor, tgt_keep: torch.Tensor) -> torch.Tensor:
        mem = self.encode(src_ids, src_keep)
        return self.decode(tgt_inp, tgt_keep, mem, src_keep)  # (B,T,V)

    @torch.no_grad()
    def greedy_decode(self, src_ids: torch.Tensor, src_keep: torch.Tensor, bos_id: int, eos_id: int, max_len: int = 128) -> torch.Tensor:
        mem = self.encode(src_ids, src_keep)
        B = src_ids.size(0)
        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=src_ids.device)
        for _ in range(max_len):
            keep = ys.ne(self.pad_id_tgt)
            logits = self.decode(ys, keep, mem, src_keep)
            next_id = logits[:, -1].argmax(dim=-1, keepdim=True)
            ys = torch.cat([ys, next_id], dim=1)
            if (next_id.squeeze(1) == eos_id).all():
                break
        return ys

    @torch.no_grad()
    def beam_search(self, src_ids: torch.Tensor, src_keep: torch.Tensor, bos_id: int, eos_id: int, beam: int = 4, max_len: int = 128, len_norm: float = 0.7) -> torch.Tensor:
        assert src_ids.size(0) == 1, "beam_search currently supports batch=1 for simplicity."
        device = src_ids.device
        mem = self.encode(src_ids, src_keep)

        sequences = [([bos_id], 0.0)]
        finished = []

        for _ in range(max_len):
            all_cands = []
            for tokens, logp in sequences:
                if tokens[-1] == eos_id:
                    finished.append((tokens, logp))
                    continue
                ys = torch.tensor(tokens, device=device).unsqueeze(0)
                keep = ys.ne(self.pad_id_tgt)
                logits = self.decode(ys, keep, mem, src_keep)
                lprobs = F.log_softmax(logits[:, -1], dim=-1).squeeze(0)
                topk = torch.topk(lprobs, k=beam)
                for idx, lp in zip(topk.indices.tolist(), topk.values.tolist()):
                    all_cands.append((tokens + [idx], logp + lp))

            if not all_cands:
                break
            all_cands.sort(key=lambda x: x[1] / ((len(x[0]) ** len_norm)), reverse=True)
            sequences = all_cands[:beam]
            if len(finished) >= beam:
                break

        if finished:
            finished.sort(key=lambda x: x[1] / ((len(x[0]) ** len_norm)), reverse=True)
            best = finished[0][0]
        else:
            best = sequences[0][0]
        return torch.tensor(best, device=device).unsqueeze(0)
