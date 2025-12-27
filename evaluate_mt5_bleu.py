#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import re
from typing import List, Tuple, Optional

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import sacrebleu


WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def has_weights(path: str) -> bool:
    return any(os.path.isfile(os.path.join(path, f)) for f in WEIGHT_FILES)


def find_newest_checkpoint(output_dir: str) -> Optional[str]:
    if not os.path.isdir(output_dir):
        return None
    best_step = -1
    best_path = None
    for name in os.listdir(output_dir):
        if not name.startswith("checkpoint-"):
            continue
        full = os.path.join(output_dir, name)
        if not os.path.isdir(full) or not has_weights(full):
            continue
        m = re.match(r"checkpoint-(\d+)$", name)
        step = int(m.group(1)) if m else -1
        if step > best_step:
            best_step = step
            best_path = full
    return best_path


def resolve_model_dir(model_dir: str) -> str:
    model_dir = os.path.abspath(model_dir)
    if has_weights(model_dir):
        return model_dir
    ckpt = find_newest_checkpoint(model_dir)
    if ckpt is not None:
        return ckpt
    raise FileNotFoundError(
        f"No weights found under '{model_dir}'. Expected {WEIGHT_FILES} either in the directory or under checkpoint-* subfolders."
    )


def read_jsonl_pairs(path: str) -> Tuple[List[str], List[str]]:
    src, tgt = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            src.append(obj["zh"])
            tgt.append(obj["en"])
    return src, tgt


@torch.inference_mode()
def batched_generate(model, tokenizer, texts: List[str], device: str, max_source_len: int, num_beams: int, max_new_tokens: int) -> List[str]:
    enc = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_source_len,
    ).to(device)
    gen = model.generate(**enc, num_beams=num_beams, max_new_tokens=max_new_tokens)
    return [s.strip() for s in tokenizer.batch_decode(gen, skip_special_tokens=True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True, help="Training output_dir (e.g., runs/mt5_small_ft) or a checkpoint-* directory")
    ap.add_argument("--test_jsonl", required=True, help="JSONL with keys zh/en")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_source_len", type=int, default=128)
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--use_safetensors", action="store_true")
    ap.add_argument("--print_samples", type=int, default=5)
    args = ap.parse_args()

    model_path = resolve_model_dir(args.model_dir)
    print(f"[info] Loading model from: {model_path}")

    model_kwargs = {}
    if args.use_safetensors:
        model_kwargs["use_safetensors"] = True

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path, **model_kwargs)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    srcs, tgts = read_jsonl_pairs(args.test_jsonl)

    preds: List[str] = []
    for i in range(0, len(srcs), args.batch_size):
        batch_src = srcs[i:i+args.batch_size]
        preds.extend(
            batched_generate(
                model, tokenizer, batch_src, device,
                max_source_len=args.max_source_len,
                num_beams=args.beam,
                max_new_tokens=args.max_new_tokens,
            )
        )

    bleu = sacrebleu.corpus_bleu(preds, [tgts]).score
    print(f"SacreBLEU: {bleu:.2f}")

    if args.print_samples > 0:
        n = min(args.print_samples, len(preds))
        for k in range(n):
            print(f"\n--- Sample {k} ---")
            print("SRC :", srcs[k])
            print("PRED:", preds[k])
            print("REF :", tgts[k])


if __name__ == "__main__":
    main()
