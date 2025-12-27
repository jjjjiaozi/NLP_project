from dataclasses import dataclass
from typing import Optional, Tuple, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


RNNType = Literal["gru", "lstm"]
AttnType = Literal["dot", "general", "additive"]


class EncoderRNN(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int = 2, rnn_type: RNNType = "gru", dropout: float = 0.1, pad_id: int = 0):
        super().__init__()
        self.pad_id = pad_id
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.rnn_type = rnn_type
        rnn_cls = nn.GRU if rnn_type == "gru" else nn.LSTM
        self.rnn = rnn_cls(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=False,
        )

    def forward(self, src_ids: torch.Tensor, src_mask: torch.Tensor):
        # src_ids: (B, S)
        emb = self.emb(src_ids)  # (B,S,D)
        lengths = src_mask.sum(dim=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
        packed_out, h = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)  # (B,S,D)
        return out, h  # encoder states, final hidden


class LuongAttention(nn.Module):
    def __init__(self, d_model: int, attn_type: AttnType = "general"):
        super().__init__()
        self.attn_type = attn_type
        if attn_type == "general":
            self.W = nn.Linear(d_model, d_model, bias=False)
        elif attn_type == "additive":
            self.Wq = nn.Linear(d_model, d_model, bias=False)
            self.Wk = nn.Linear(d_model, d_model, bias=False)
            self.v = nn.Linear(d_model, 1, bias=False)

    def score(self, query: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        """
        query: (B, D)
        keys:  (B, S, D)
        returns scores: (B, S)
        """
        if self.attn_type == "dot":
            return torch.einsum("bd,bsd->bs", query, keys)
        if self.attn_type == "general":
            keys2 = self.W(keys)
            return torch.einsum("bd,bsd->bs", query, keys2)
        # additive (Bahdanau-style)
        q = self.Wq(query).unsqueeze(1)  # (B,1,D)
        k = self.Wk(keys)               # (B,S,D)
        x = torch.tanh(q + k)
        return self.v(x).squeeze(-1)    # (B,S)


    def forward(self, query: torch.Tensor, keys: torch.Tensor, key_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        query: (B, D)
        keys:  (B, S, D)
        key_mask: (B, S) True for tokens, False for pad
        returns:
          context: (B, D)
          attn: (B, S)
        """
        scores = self.score(query, keys)  # (B,S)
        scores = scores.masked_fill(~key_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        context = torch.einsum("bs,bsd->bd", attn, keys)
        return context, attn


class DecoderRNN(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int = 2, rnn_type: RNNType = "gru", dropout: float = 0.1, pad_id: int = 0, attn_type: AttnType = "general"):
        super().__init__()
        self.pad_id = pad_id
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.attn = LuongAttention(d_model, attn_type=attn_type)
        self.rnn_type = rnn_type
        rnn_cls = nn.GRU if rnn_type == "gru" else nn.LSTM
        self.rnn = rnn_cls(
            input_size=d_model + d_model,  # emb + context
            hidden_size=d_model,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=False,
        )
        self.out = nn.Linear(d_model + d_model + d_model, vocab_size)  # hidden + context + emb
        self.dropout = nn.Dropout(dropout)

    def step(self, y_prev: torch.Tensor, state, enc_out: torch.Tensor, enc_mask: torch.Tensor):
        """
        One decoding step.
        y_prev: (B,)
        state: hidden or (h,c)
        enc_out: (B,S,D)
        enc_mask: (B,S)
        """
        emb = self.dropout(self.emb(y_prev))  # (B,D)

        # query is top layer hidden
        if self.rnn_type == "gru":
            h_top = state[-1]  # (B,D)
        else:
            h, c = state
            h_top = h[-1]

        context, attn = self.attn(h_top, enc_out, enc_mask)  # (B,D), (B,S)
        rnn_in = torch.cat([emb, context], dim=-1).unsqueeze(1)  # (B,1,2D)
        out, new_state = self.rnn(rnn_in, state)  # out: (B,1,D)
        out = out.squeeze(1)  # (B,D)
        logits = self.out(torch.cat([out, context, emb], dim=-1))  # (B,V)
        return logits, new_state, attn


class Seq2Seq(nn.Module):
    def __init__(
        self,
        src_vocab: int,
        tgt_vocab: int,
        d_model: int = 512,
        n_layers: int = 2,
        rnn_type: RNNType = "gru",
        attn_type: AttnType = "general",
        dropout: float = 0.1,
        pad_id_src: int = 0,
        pad_id_tgt: int = 0,
    ):
        super().__init__()
        self.encoder = EncoderRNN(src_vocab, d_model, n_layers=n_layers, rnn_type=rnn_type, dropout=dropout, pad_id=pad_id_src)
        self.decoder = DecoderRNN(tgt_vocab, d_model, n_layers=n_layers, rnn_type=rnn_type, dropout=dropout, pad_id=pad_id_tgt, attn_type=attn_type)
        self.rnn_type = rnn_type
        self.pad_id_tgt = pad_id_tgt

    def forward(self, src_ids: torch.Tensor, src_mask: torch.Tensor, tgt_inp: torch.Tensor, teacher_forcing: float = 1.0) -> torch.Tensor:
        """
        Returns logits: (B, T, V) where T = tgt_inp_len
        tgt_inp is shifted (starts with BOS).
        """
        enc_out, enc_state = self.encoder(src_ids, src_mask)

        B, T = tgt_inp.shape
        logits_all = []
        y_prev = tgt_inp[:, 0]  # BOS

        state = enc_state
        for t in range(T):
            if t == 0:
                y_prev = tgt_inp[:, 0]
            else:
                use_teacher = (torch.rand(B, device=tgt_inp.device) < teacher_forcing)
                y_teacher = tgt_inp[:, t]
                y_model = logits.argmax(dim=-1)  # from previous step
                y_prev = torch.where(use_teacher, y_teacher, y_model)

            logits, state, _ = self.decoder.step(y_prev, state, enc_out, src_mask)
            logits_all.append(logits.unsqueeze(1))

        return torch.cat(logits_all, dim=1)  # (B,T,V)

    @torch.no_grad()
    def greedy_decode(self, src_ids: torch.Tensor, src_mask: torch.Tensor, bos_id: int, eos_id: int, max_len: int = 128) -> torch.Tensor:
        enc_out, state = self.encoder(src_ids, src_mask)
        B = src_ids.size(0)
        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=src_ids.device)
        for _ in range(max_len):
            y_prev = ys[:, -1]
            logits, state, _ = self.decoder.step(y_prev, state, enc_out, src_mask)
            next_id = logits.argmax(dim=-1, keepdim=True)
            ys = torch.cat([ys, next_id], dim=1)
            if (next_id.squeeze(1) == eos_id).all():
                break
        return ys

    @torch.no_grad()
    def beam_search(self, src_ids: torch.Tensor, src_mask: torch.Tensor, bos_id: int, eos_id: int, beam: int = 4, max_len: int = 128, len_norm: float = 0.7):
        """
        Simple beam search for batch=1 (good enough for evaluation loops).
        Returns token ids (1, L).
        """
        assert src_ids.size(0) == 1, "beam_search currently supports batch=1 for simplicity."
        device = src_ids.device
        enc_out, state0 = self.encoder(src_ids, src_mask)

        sequences = [([bos_id], 0.0, state0)]  # tokens, logp, state
        finished = []

        for _ in range(max_len):
            all_cands = []
            for tokens, logp, state in sequences:
                if tokens[-1] == eos_id:
                    finished.append((tokens, logp))
                    continue
                y_prev = torch.tensor([tokens[-1]], device=device)
                logits, new_state, _ = self.decoder.step(y_prev, state, enc_out, src_mask)
                lprobs = F.log_softmax(logits, dim=-1).squeeze(0)  # (V,)
                topk = torch.topk(lprobs, k=beam)
                for idx, lp in zip(topk.indices.tolist(), topk.values.tolist()):
                    all_cands.append((tokens + [idx], logp + lp, new_state))

            if not all_cands:
                break
            # rank by length-normalized score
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
