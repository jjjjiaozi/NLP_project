import argparse
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import inspect
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    set_seed,
)

import sacrebleu


def extract_pair(obj: Dict) -> Tuple[str, str]:
    # dataset uses keys: zh (source), en (target)
    return obj["zh"], obj["en"]


@dataclass
class JsonlPairs:
    src: List[str]
    tgt: List[str]


def read_jsonl(path: str) -> JsonlPairs:
    src, tgt = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            s, t = extract_pair(obj)
            src.append(s)
            tgt.append(t)
    return JsonlPairs(src=src, tgt=tgt)


class PairsDataset(torch.utils.data.Dataset):
    def __init__(self, pairs: JsonlPairs, tokenizer, max_source_len: int, max_target_len: int):
        self.src = pairs.src
        self.tgt = pairs.tgt
        self.tok = tokenizer
        self.max_source_len = max_source_len
        self.max_target_len = max_target_len

    def __len__(self):
        return len(self.src)

    def __getitem__(self, idx):
        src = self.src[idx]
        tgt = self.tgt[idx]
        model_in = self.tok(
            src,
            max_length=self.max_source_len,
            truncation=True,
            padding=False,
            return_tensors=None,
        )
        # For modern transformers, this context manager is deprecated but still works across versions.
        try:
            with self.tok.as_target_tokenizer():
                labels = self.tok(
                    tgt,
                    max_length=self.max_target_len,
                    truncation=True,
                    padding=False,
                    return_tensors=None,
                )["input_ids"]
        except Exception:
            labels = self.tok(
                text_target=tgt,
                max_length=self.max_target_len,
                truncation=True,
                padding=False,
                return_tensors=None,
            )["input_ids"]

        model_in["labels"] = labels
        return model_in


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--valid_jsonl", required=True)
    ap.add_argument("--model_name", default="google/mt5-small")
    ap.add_argument("--model_name_or_path", type=str, default=None, help="HF model id or local path (preferred). If not set, fallback to --model_name.")
    ap.add_argument("--revision", default=None, help="HF revision/branch/tag, e.g. refs/pr/15 for safetensors PR")
    ap.add_argument("--use_safetensors", action="store_true", help="force loading safetensors if available")
    ap.add_argument("--output_dir", required=True)

    ap.add_argument("--batch_size", type=int, default=16, help="per-device batch size")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max_source_len", type=int, default=128)
    ap.add_argument("--max_target_len", type=int, default=128)

    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--eval_beam", type=int, default=4)
    ap.add_argument("--eval_max_new_tokens", type=int, default=128)

    # speed/memory knobs
    ap.add_argument("--gradient_checkpointing", action="store_true")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--save_total_limit", type=int, default=2)

    args = ap.parse_args()

    # Backward/forward compatible model argument handling
    if getattr(args, 'model_name_or_path', None) is None:
        # Older scripts/commands may only pass --model_name
        if hasattr(args, 'model_name') and args.model_name is not None:
            args.model_name_or_path = args.model_name
        else:
            raise ValueError('Please provide --model_name_or_path (or --model_name).')


    set_seed(args.seed)

    # H100: TF32 speeds up matmul with minimal quality impact
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Tokenizer: try fast first, fall back to slow (avoids protobuf issues)

    # if args.revision:
    #     tok_kwargs["revision"] = args.revision
    # try:
    #     tokenizer = AutoTokenizer.from_pretrained(args.model_name, **tok_kwargs)
    # except Exception as e:
    #     print(f"[warn] fast tokenizer failed ({e}); falling back to slow tokenizer.")
    #     tok_kwargs["use_fast"] = False
    #     tokenizer = AutoTokenizer.from_pretrained(args.model_name, **tok_kwargs)
    
    tok_kwargs = {}
    if hasattr(args, "revision") and args.revision:
        tok_kwargs["revision"] = args.revision

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        **tok_kwargs
    )


    model_kwargs = {}
    if args.revision:
        model_kwargs["revision"] = args.revision
    if args.use_safetensors:
        model_kwargs["use_safetensors"] = True

    # Load model. Newer Transformers restrict torch.load for security reasons unless torch>=2.6.
    # To avoid torch.load, prefer safetensors when available.
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name_or_path, **model_kwargs)
    except ValueError as e:
        msg = str(e)
        # If torch is too old for torch.load, retry with safetensors (if available), otherwise give a clear error.
        if ("upgrade torch to at least v2.6" in msg) or ("CVE-2025-32434" in msg):
            if not model_kwargs.get("use_safetensors", False):
                model_kwargs2 = dict(model_kwargs)
                model_kwargs2["use_safetensors"] = True
                try:
                    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name_or_path, **model_kwargs2)
                except Exception:
                    raise ValueError(
                        "Your torch version is < 2.6, so Transformers blocks loading PyTorch .bin weights via torch.load "
                        "due to CVE-2025-32434.\n"
                        "Fix options:\n"
                        "  1) Upgrade torch to >= 2.6 in this env; OR\n"
                        "  2) Use a checkpoint that provides safetensors weights and run with --use_safetensors.\n"
                        f"Model/Path: {args.model_name_or_path}"
                    ) from e
            else:
                raise
        else:
            raise

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    train_pairs = read_jsonl(args.train_jsonl)
    valid_pairs = read_jsonl(args.valid_jsonl)

    train_ds = PairsDataset(train_pairs, tokenizer, args.max_source_len, args.max_target_len)
    valid_ds = PairsDataset(valid_pairs, tokenizer, args.max_source_len, args.max_target_len)

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding="longest")

    def compute_metrics(eval_pred):
        """Compute sacreBLEU.

        Notes:
        - Depending on Transformers version/config, `preds` can be:
          * generated token ids (preferred; predict_with_generate=True)
          * a tuple where the first element is token ids
          * logits (float array) if generation is disabled
        - Fast tokenizers can crash if token ids contain negative values (e.g. -100)
          or extremely large ints. We sanitize ids defensively.
        """

        preds, labels = eval_pred

        # Unwrap tuple outputs (some versions return (sequences, ...)).
        if isinstance(preds, tuple):
            preds = preds[0]

        preds = np.asarray(preds)
        labels = np.asarray(labels)

        # If preds are logits, convert to token ids.
        if preds.ndim == 3:  # (batch, seq, vocab)
            preds = preds.argmax(axis=-1)

        # Replace ignored label ids.
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

        # Sanitize predictions to avoid tokenizer overflow errors.
        # Negative ids can appear in edge cases; clip them to pad_token_id.
        preds = np.where(preds < 0, tokenizer.pad_token_id, preds)

        # Clip any out-of-vocab ids (defensive; should not happen with generation).
        vocab_size = getattr(tokenizer, "vocab_size", None)
        if vocab_size is None:
            try:
                vocab_size = len(tokenizer)
            except Exception:
                vocab_size = None
        if vocab_size is not None:
            preds = np.clip(preds, 0, vocab_size - 1)

        preds = preds.astype(np.int64, copy=False)
        labels = labels.astype(np.int64, copy=False)

        pred_str = tokenizer.batch_decode(preds, skip_special_tokens=True)
        label_str = tokenizer.batch_decode(labels, skip_special_tokens=True)
        bleu = sacrebleu.corpus_bleu(pred_str, [label_str]).score
        # Make BLEU visible in stdout (Trainer will also log it as eval_bleu)
        print(f"[eval] BLEU: {bleu:.2f}")
        return {"bleu": bleu}

    # Transformers renamed `evaluation_strategy` -> `eval_strategy` in newer versions.
    # Use signature inspection to stay compatible across versions.
    ta_kwargs = dict(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        save_strategy="epoch",
        predict_with_generate=True,
        generation_num_beams=args.eval_beam,
        load_best_model_at_end=True,
        metric_for_best_model="bleu",
        greater_is_better=True,
        logging_strategy='steps',
        logging_steps=50,
        bf16=args.bf16,
        fp16=args.fp16,
        dataloader_num_workers=args.num_workers,
        save_total_limit=args.save_total_limit,
        report_to=[],
    )
    sig = inspect.signature(Seq2SeqTrainingArguments.__init__)
    if "eval_strategy" in sig.parameters:
        ta_kwargs["eval_strategy"] = "epoch"
    else:
        ta_kwargs["evaluation_strategy"] = "epoch"

    # `generation_max_new_tokens` was introduced in newer Transformers; older versions use `generation_max_length`.
    if "generation_max_new_tokens" in sig.parameters:
        ta_kwargs["generation_max_new_tokens"] = args.eval_max_new_tokens
    elif "generation_max_length" in sig.parameters:
        ta_kwargs["generation_max_length"] = args.eval_max_new_tokens


    training_args = Seq2SeqTrainingArguments(**ta_kwargs)

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print("Saved fine-tuned model to:", args.output_dir)
    print("Best valid BLEU:", trainer.state.best_metric)


if __name__ == "__main__":
    # Ensure NCCL/ProcessGroup is torn down cleanly on exceptions.
    try:
        main()
    finally:
        try:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass