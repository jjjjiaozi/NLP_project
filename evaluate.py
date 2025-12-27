import argparse
from pathlib import Path

import torch

from nmt.tokenization import SentencePieceTokenizer
from nmt.data import JsonlParallelDataset
from nmt.models.rnn_seq2seq import Seq2Seq
from nmt.models.transformer import TransformerNMT
from nmt.metrics import corpus_bleu
from nmt.utils import load_checkpoint


def load_ckpt_dict(path: str, map_location):
    """Load checkpoint as a dict without requiring a matching model architecture."""
    return torch.load(path, map_location=map_location)

def infer_rnn_attn_type(state_dict: dict) -> str:
    """Infer attention type from checkpoint keys when config is missing."""
    keys = state_dict.keys()
    if any(("decoder.attn.Wq.weight" in k) for k in keys):
        return "additive"
    if any(("decoder.attn.W.weight" in k) for k in keys):
        return "general"
    return "dot"

def build_model(
    model_type: str,
    sp_src: SentencePieceTokenizer,
    sp_tgt: SentencePieceTokenizer,
    ckpt_path: str,
    device,
    rnn_type_override: str = None,
    attn_override: str = None,
):
    """Build model from checkpoint config (or infer) and load weights."""
    ckpt = load_ckpt_dict(ckpt_path, map_location=device)
    cfg = ckpt.get("config", {}) or {}
    sd = ckpt.get("model", {}) or {}

    if model_type == "rnn":
        d_model = int(cfg.get("d_model", 512))
        rnn_type = str(rnn_type_override or cfg.get("rnn_type", "gru"))
        attn_type = attn_override or cfg.get("attn", cfg.get("attn_type", None))
        if attn_type is None:
            attn_type = infer_rnn_attn_type(sd)
        attn_type = str(attn_type)
        dropout = float(cfg.get("dropout", 0.1))

        model = Seq2Seq(
            sp_src.vocab_size(), sp_tgt.vocab_size(),
            d_model=d_model,
            n_layers=2,
            rnn_type=rnn_type,
            attn_type=attn_type,
            dropout=dropout,
            pad_id_src=sp_src.pad_id,
            pad_id_tgt=sp_tgt.pad_id,
        ).to(device)

        model.load_state_dict(sd, strict=True)
        return model

    if model_type == "transformer":
        d_model = int(cfg.get("d_model", 512))
        n_heads = int(cfg.get("n_heads", 8))
        n_layers = int(cfg.get("n_layers", 6))
        d_ff = int(cfg.get("d_ff", 2048))
        dropout = float(cfg.get("dropout", 0.1))
        pos_encoding = str(cfg.get("pos_encoding", "absolute"))
        norm = str(cfg.get("norm", "layernorm"))

        model = TransformerNMT(
            sp_src.vocab_size(), sp_tgt.vocab_size(),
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

        model.load_state_dict(sd, strict=True)
        return model

    raise ValueError("model_type must be rnn or transformer")

@torch.no_grad()
def translate(model, dataset: JsonlParallelDataset, sp_src, sp_tgt, device, beam: int, max_len: int):
    model.eval()
    hyps, refs = [], []
    for src, ref in dataset.raw:
        src_ids = torch.tensor(sp_src.encode(src), device=device).unsqueeze(0)
        src_keep = src_ids.ne(sp_src.pad_id)
        if beam <= 1:
            out = model.greedy_decode(src_ids, src_keep, bos_id=sp_tgt.bos_id, eos_id=sp_tgt.eos_id, max_len=max_len)
        else:
            out = model.beam_search(src_ids, src_keep, bos_id=sp_tgt.bos_id, eos_id=sp_tgt.eos_id, beam=beam, max_len=max_len)
        hyp = sp_tgt.decode(out.squeeze(0).tolist())
        hyps.append(hyp)
        refs.append(ref)
    return hyps, refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_type", choices=["rnn", "transformer"], required=True)
    ap.add_argument("--rnn_type", choices=["gru", "lstm"], default=None, help="(rnn) override rnn_type")
    ap.add_argument("--attn", choices=["dot", "general", "additive"], default=None, help="(rnn) override attention type")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--spm_src", required=True)
    ap.add_argument("--spm_tgt", required=True)
    ap.add_argument("--test_jsonl", required=True)
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=128)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp_src = SentencePieceTokenizer(args.spm_src)
    sp_tgt = SentencePieceTokenizer(args.spm_tgt)

    ds = JsonlParallelDataset(args.test_jsonl, sp_src, sp_tgt, max_len=512)

    model = build_model(args.model_type, sp_src, sp_tgt, args.ckpt, device, rnn_type_override=args.rnn_type, attn_override=args.attn)
    hyps, refs = translate(model, ds, sp_src, sp_tgt, device, beam=args.beam, max_len=args.max_len)
    bleu = corpus_bleu(hyps, refs)
    print(f"BLEU={bleu:.2f}")

    out_path = Path(args.ckpt).parent / f"pred_beam{args.beam}.txt"
    out_path.write_text("\n".join(hyps), encoding="utf-8")
    print("Saved predictions to:", out_path)


if __name__ == "__main__":
    main()
