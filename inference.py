#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
inference.py — One-click inference script for AP0004 NMT project.

What this script does
---------------------
- Loads SentencePiece tokenizers (spm/src.model, spm/tgt.model)
- Loads a checkpoint (best.pt) for either:
    (A) RNN Seq2Seq (GRU/LSTM + attention)
    (B) Transformer encoder–decoder
- Translates:
    - a single sentence (--input "..."), or
    - a text file (--input_file file.txt; one sentence per line)
- Supports greedy (beam=1) and beam search (beam>1)

Examples
--------
# 1) Transformer, beam search
python inference.py \
  --model_type transformer \
  --ckpt runs/tx_rel_ln/best.pt \
  --spm_src spm/src.model --spm_tgt spm/tgt.model \
  --beam 4 --max_len 128 \
  --input "今天的天气很好，我们去图书馆学习。"

# 2) RNN (additive attention), batch translate a file
python inference.py \
  --model_type rnn --rnn_type gru --attn additive \
  --ckpt runs/rnn_gru_add_tf1/best.pt \
  --spm_src spm/src.model --spm_tgt spm/tgt.model \
  --beam 4 --max_len 128 \
  --input_file inputs.txt --output_file outputs.txt

Tips if it "hangs"
------------------
1) Beam search can be slow on CPU. Try:
   --device cuda:0   (if GPU is available) OR set --beam 1 --max_len 64
2) Use --verbose to see progress prints.
"""

import argparse
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch

from nmt.tokenization import SentencePieceTokenizer
from nmt.models.rnn_seq2seq import Seq2Seq
from nmt.models.transformer import TransformerNMT


def _log(msg: str, verbose: bool):
    if verbose:
        print(msg, flush=True)


def load_ckpt_dict(path: str, map_location):
    """Load checkpoint as a dict without requiring a matching model architecture."""
    return torch.load(path, map_location=map_location)


def infer_rnn_attn_type(state_dict: dict) -> str:
    """Infer attention type from checkpoint keys when config is missing."""
    keys = state_dict.keys()
    if any("decoder.attn.Wq.weight" in k for k in keys):
        return "additive"
    if any("decoder.attn.W.weight" in k for k in keys):
        return "general"
    return "dot"


def build_model(
    model_type: str,
    sp_src: SentencePieceTokenizer,
    sp_tgt: SentencePieceTokenizer,
    ckpt_path: str,
    device: torch.device,
    rnn_type_override: Optional[str] = None,
    attn_override: Optional[str] = None,
    verbose: bool = False,
):
    """
    Build model from checkpoint config (or infer) and load weights.

    The checkpoint is expected to be a dict with keys like:
      - "model": state_dict
      - "config": (optional) hyperparameters
    """
    t0 = time.time()
    _log(f"[1/4] Loading checkpoint: {ckpt_path}", verbose)
    ckpt = load_ckpt_dict(ckpt_path, map_location=device)
    cfg = ckpt.get("config", {}) or {}
    sd = ckpt.get("model", {}) or {}
    _log(f"      checkpoint loaded in {time.time()-t0:.2f}s", verbose)

    if model_type == "rnn":
        # Prefer config; allow CLI override; otherwise infer from state_dict keys.
        d_model = int(cfg.get("d_model", 512))
        rnn_type = str(rnn_type_override or cfg.get("rnn_type", "gru"))
        attn_type = attn_override or cfg.get("attn", cfg.get("attn_type", None))
        if attn_type is None:
            attn_type = infer_rnn_attn_type(sd)
        attn_type = str(attn_type)
        dropout = float(cfg.get("dropout", 0.1))

        _log(f"[2/4] Building RNN model: rnn_type={rnn_type}, attn={attn_type}, d_model={d_model}", verbose)
        model = Seq2Seq(
            sp_src.vocab_size(),
            sp_tgt.vocab_size(),
            d_model=d_model,
            n_layers=2,  # required by assignment
            rnn_type=rnn_type,
            attn_type=attn_type,
            dropout=dropout,
            pad_id_src=sp_src.pad_id,
            pad_id_tgt=sp_tgt.pad_id,
        ).to(device)

        _log("[3/4] Loading weights into model (strict=True)", verbose)
        model.load_state_dict(sd, strict=True)
        _log("[4/4] Model ready.", verbose)
        return model

    if model_type == "transformer":
        d_model = int(cfg.get("d_model", 512))
        n_heads = int(cfg.get("n_heads", 8))
        n_layers = int(cfg.get("n_layers", 6))
        d_ff = int(cfg.get("d_ff", 2048))
        dropout = float(cfg.get("dropout", 0.1))
        pos_encoding = str(cfg.get("pos_encoding", "absolute"))
        norm = str(cfg.get("norm", "layernorm"))

        _log(f"[2/4] Building Transformer: d_model={d_model}, heads={n_heads}, layers={n_layers}, pos={pos_encoding}, norm={norm}", verbose)
        model = TransformerNMT(
            sp_src.vocab_size(),
            sp_tgt.vocab_size(),
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            dropout=dropout,
            pos_encoding=pos_encoding,
            norm=norm,
            pad_id_src=sp_src.pad_id,
            pad_id_tgt=sp_tgt.pad_id,
        ).to(device)

        _log("[3/4] Loading weights into model (strict=True)", verbose)
        model.load_state_dict(sd, strict=True)
        _log("[4/4] Model ready.", verbose)
        return model

    raise ValueError("model_type must be 'rnn' or 'transformer'")


def read_lines(input_text: Optional[str], input_file: Optional[str]) -> List[str]:
    if input_text and input_file:
        raise SystemExit("Please provide only one of --input or --input_file, not both.")
    if (not input_text) and (not input_file):
        raise SystemExit("Please provide --input or --input_file.")

    if input_text:
        return [input_text.strip()]

    p = Path(input_file)
    if not p.exists():
        raise SystemExit(f"Input file not found: {p}")
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines()]


@torch.inference_mode()
def translate_lines(
    model,
    lines: List[str],
    sp_src: SentencePieceTokenizer,
    sp_tgt: SentencePieceTokenizer,
    device: torch.device,
    beam: int,
    max_len: int,
    verbose: bool = False,
    print_every: int = 20,
) -> List[str]:
    model.eval()
    outs: List[str] = []
    t_all = time.time()

    for i, src in enumerate(lines, start=1):
        src = src.strip()
        if not src:
            outs.append("")
            continue

        # Encode
        src_ids = torch.tensor(sp_src.encode(src), device=device).unsqueeze(0)  # (1, S)
        src_keep = src_ids.ne(sp_src.pad_id)  # (1, S)

        # Decode
        t0 = time.time()
        if beam <= 1:
            pred = model.greedy_decode(
                src_ids, src_keep,
                bos_id=sp_tgt.bos_id,
                eos_id=sp_tgt.eos_id,
                max_len=max_len,
            )
        else:
            pred = model.beam_search(
                src_ids, src_keep,
                bos_id=sp_tgt.bos_id,
                eos_id=sp_tgt.eos_id,
                beam=beam,
                max_len=max_len,
            )
        dt = time.time() - t0

        hyp = sp_tgt.decode(pred.squeeze(0).tolist())
        outs.append(hyp)

        if verbose and (i % print_every == 0 or i == 1 or i == len(lines)):
            _log(f"[decode] {i}/{len(lines)} done, last_time={dt:.2f}s", verbose)

    _log(f"[done] translated {len(lines)} lines in {time.time()-t_all:.2f}s", verbose)
    return outs


def main():
    ap = argparse.ArgumentParser(description="One-click inference for NMT checkpoints.")
    ap.add_argument("--model_type", choices=["rnn", "transformer"], required=True)
    ap.add_argument("--ckpt", required=True, help="Path to best.pt checkpoint")
    ap.add_argument("--spm_src", required=True, help="Path to SentencePiece source model, e.g., spm/src.model")
    ap.add_argument("--spm_tgt", required=True, help="Path to SentencePiece target model, e.g., spm/tgt.model")

    # RNN overrides (optional; helps avoid checkpoint mismatch when config is missing)
    ap.add_argument("--rnn_type", choices=["gru", "lstm"], default=None, help="(rnn) override rnn_type")
    ap.add_argument("--attn", choices=["dot", "general", "additive"], default=None, help="(rnn) override attention type")

    # Input / output
    ap.add_argument("--input", type=str, default=None, help="Translate a single Chinese sentence")
    ap.add_argument("--input_file", type=str, default=None, help="Translate a text file (one sentence per line)")
    ap.add_argument("--output_file", type=str, default=None, help="Where to save translations (one per line)")

    # Decoding
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=128)

    # Device / verbose
    ap.add_argument("--device", type=str, default=None, help="e.g., cuda, cuda:0, cpu (default: auto)")
    ap.add_argument("--verbose", action="store_true", help="Print progress and timing (recommended for debugging)")
    ap.add_argument("--print_every", type=int, default=20, help="When --verbose, print progress every N lines")
    args = ap.parse_args()

    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    _log(f"[env] device={device}", args.verbose)

    # Tokenizers
    _log("[init] loading SentencePiece tokenizers...", args.verbose)
    sp_src = SentencePieceTokenizer(args.spm_src)
    sp_tgt = SentencePieceTokenizer(args.spm_tgt)
    _log(f"[init] sp_src_vocab={sp_src.vocab_size()} sp_tgt_vocab={sp_tgt.vocab_size()}", args.verbose)

    # Model
    model = build_model(
        args.model_type,
        sp_src,
        sp_tgt,
        args.ckpt,
        device,
        rnn_type_override=args.rnn_type,
        attn_override=args.attn,
        verbose=args.verbose,
    )

    # Inputs
    lines = read_lines(args.input, args.input_file)
    _log(f"[data] {len(lines)} line(s) to translate", args.verbose)

    # Translate
    hyps = translate_lines(
        model,
        lines,
        sp_src,
        sp_tgt,
        device,
        beam=args.beam,
        max_len=args.max_len,
        verbose=args.verbose,
        print_every=args.print_every,
    )

    # Print translations (always)
    for hyp in hyps:
        print(hyp)

    # Save
    if args.output_file:
        outp = Path(args.output_file)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text("\n".join(hyps), encoding="utf-8")
        print(f"[saved] {outp}", flush=True)


if __name__ == "__main__":
    main()
