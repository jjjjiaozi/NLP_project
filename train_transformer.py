import argparse
from pathlib import Path

import csv

import torch
import torch.nn.functional as F
from tqdm import tqdm

from nmt.tokenization import SentencePieceTokenizer
from nmt.data import JsonlParallelDataset, make_dataloader
from nmt.models.transformer import TransformerNMT
from nmt.metrics import corpus_bleu
from nmt.utils import set_seed, save_checkpoint


def transformer_lr(step: int, d_model: int, warmup: int, base_lr: float):
    # classic "Noam" schedule scaled by base_lr
    step = max(step, 1)
    return base_lr * (d_model ** -0.5) * min(step ** -0.5, step * (warmup ** -1.5))


@torch.no_grad()
def translate_dataset(model, dataset, sp_src, sp_tgt, device, beam: int, max_len: int):
    model.eval()
    hyps, refs = [], []
    for src, ref in dataset.raw:
        src_ids = torch.tensor(sp_src.encode(src), device=device).unsqueeze(0)
        src_keep = src_ids.ne(sp_src.pad_id)
        if beam <= 1:
            out_ids = model.greedy_decode(src_ids, src_keep, bos_id=sp_tgt.bos_id, eos_id=sp_tgt.eos_id, max_len=max_len)
        else:
            out_ids = model.beam_search(src_ids, src_keep, bos_id=sp_tgt.bos_id, eos_id=sp_tgt.eos_id, beam=beam, max_len=max_len)
        hyp = sp_tgt.decode(out_ids.squeeze(0).tolist())
        hyps.append(hyp)
        refs.append(ref)
    return hyps, refs


def label_smoothed_nll_loss(logits, target, ignore_index, eps: float):
    # logits: (N,V), target: (N,)
    log_probs = F.log_softmax(logits, dim=-1)
    nll = F.nll_loss(log_probs, target, reduction="none", ignore_index=ignore_index)
    smooth = -log_probs.mean(dim=-1)
    if ignore_index is not None:
        mask = target.ne(ignore_index)
        nll = nll[mask]
        smooth = smooth[mask]
    loss = (1 - eps) * nll.mean() + eps * smooth.mean()
    return loss


def plot_metrics_csv(metrics_csv: Path, out_prefix: Path):
    """Plot loss/BLEU curves from metrics.csv if matplotlib is available."""
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[plot] matplotlib not available, skip plotting. ({e})")
        return

    epochs, loss, bleu = [], [], []
    with open(metrics_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            loss.append(float(row["train_loss"]))
            bleu.append(float(row["valid_bleu"]))

    if not epochs:
        return

    # Loss curve
    plt.figure()
    plt.plot(epochs, loss)
    plt.xlabel("Epoch")
    plt.ylabel("Train Loss")
    plt.title("Training Loss")
    loss_path = out_prefix.with_name(out_prefix.stem + "_loss.png")
    plt.savefig(str(loss_path), dpi=200, bbox_inches="tight")
    plt.close()

    # BLEU curve
    plt.figure()
    plt.plot(epochs, bleu)
    plt.xlabel("Epoch")
    plt.ylabel("Valid BLEU")
    plt.title("Validation BLEU")
    bleu_path = out_prefix.with_name(out_prefix.stem + "_bleu.png")
    plt.savefig(str(bleu_path), dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[plot] saved: {loss_path} and {bleu_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--valid_jsonl", required=True)
    ap.add_argument("--spm_src", required=True)
    ap.add_argument("--spm_tgt", required=True)

    ap.add_argument("--pos_encoding", choices=["absolute", "relative"], default="absolute")
    ap.add_argument("--norm", choices=["layernorm", "rmsnorm"], default="layernorm")

    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--n_layers", type=int, default=6)
    ap.add_argument("--d_ff", type=int, default=2048)
    ap.add_argument("--dropout", type=float, default=0.1)

    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--max_tokens", type=int, default=24000)
    ap.add_argument("--lr", type=float, default=1.0, help="base lr multiplier for Noam schedule")
    ap.add_argument("--warmup_steps", type=int, default=4000)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--amp", choices=["no", "fp16", "bf16"], default="bf16")
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--eval_beam", type=int, default=4)
    ap.add_argument("--eval_max_len", type=int, default=128)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sp_src = SentencePieceTokenizer(args.spm_src)
    sp_tgt = SentencePieceTokenizer(args.spm_tgt)


    config = {
        'model_type': 'transformer',
        'pos_encoding': args.pos_encoding,
        'norm': args.norm,
        'd_model': args.d_model,
        'n_heads': args.n_heads,
        'n_layers': args.n_layers,
        'd_ff': args.d_ff,
        'dropout': args.dropout,
    }

    train_ds = JsonlParallelDataset(args.train_jsonl, sp_src, sp_tgt, max_len=args.max_len)
    valid_ds = JsonlParallelDataset(args.valid_jsonl, sp_src, sp_tgt, max_len=args.max_len)

    train_dl = make_dataloader(train_ds, sp_src.pad_id, sp_tgt.pad_id, max_tokens=args.max_tokens, shuffle=True)
    valid_dl = make_dataloader(valid_ds, sp_src.pad_id, sp_tgt.pad_id, max_tokens=args.max_tokens, shuffle=False)

    model = TransformerNMT(
        src_vocab=sp_src.vocab_size(),
        tgt_vocab=sp_tgt.vocab_size(),
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        pos_encoding=args.pos_encoding,
        norm=args.norm,
        pad_id_src=sp_src.pad_id,
        pad_id_tgt=sp_tgt.pad_id,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-9)  # actual lr set per step

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # --- metrics logging (for report curves) ---
    metrics_path = save_dir / "metrics.csv"
    new_metrics = not metrics_path.exists()
    metrics_f = open(metrics_path, "a", newline="", encoding="utf-8")
    metrics_w = csv.writer(metrics_f)
    if new_metrics:
        metrics_w.writerow(["epoch", "train_loss", "valid_bleu"])


    best_bleu = -1.0
    global_step = 0

    use_amp = args.amp != "no"
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp == "fp16"))

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_tokens = 0
        pbar = tqdm(train_dl, desc=f"epoch {epoch}/{args.epochs}")
        for batch in pbar:
            global_step += 1
            src_ids = batch.src_ids.to(device, non_blocking=True)
            src_keep = batch.src_mask.to(device, non_blocking=True)
            tgt_inp = batch.tgt_inp.to(device, non_blocking=True)
            tgt_out = batch.tgt_out.to(device, non_blocking=True)
            tgt_keep = tgt_inp.ne(sp_tgt.pad_id)

            lr = transformer_lr(global_step, args.d_model, args.warmup_steps, args.lr)
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(src_ids, src_keep, tgt_inp, tgt_keep)  # (B,T,V)
                loss = label_smoothed_nll_loss(
                    logits.view(-1, logits.size(-1)),
                    tgt_out.view(-1),
                    ignore_index=sp_tgt.pad_id,
                    eps=args.label_smoothing,
                )

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

            # accumulate token-level loss for epoch summary
            batch_tokens = tgt_out.ne(sp_tgt.pad_id).sum().item()
            total_loss += loss.item() * batch_tokens
            total_tokens += batch_tokens

            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")

        hyps, refs = translate_dataset(model, valid_ds, sp_src, sp_tgt, device, beam=args.eval_beam, max_len=args.eval_max_len)
        bleu = corpus_bleu(hyps, refs)
        print(f"[valid] BLEU={bleu:.2f}")

        train_loss = total_loss / max(1, total_tokens)
        metrics_w.writerow([epoch, f"{train_loss:.6f}", f"{bleu:.4f}"])
        metrics_f.flush()
        plot_metrics_csv(metrics_path, save_dir / "curves.png")


        save_checkpoint(str(save_dir / "last.pt"), model, opt, extra={"epoch": epoch, "bleu": bleu, "global_step": global_step, "config": config})
        if bleu > best_bleu:
            best_bleu = bleu
            save_checkpoint(str(save_dir / "best.pt"), model, opt, extra={"epoch": epoch, "bleu": bleu, "global_step": global_step, "config": config})
            print(f"  new best: {best_bleu:.2f}")

    metrics_f.close()
    print("Done. Best BLEU:", best_bleu)


if __name__ == "__main__":
    main()
