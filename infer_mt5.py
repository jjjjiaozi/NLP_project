import argparse
import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def find_model_dir(model_dir):
    # 优先使用根目录（训练结束后通常在这里）
    if os.path.isfile(os.path.join(model_dir, "model.safetensors")) or \
       os.path.isfile(os.path.join(model_dir, "pytorch_model.bin")):
        return model_dir

    # 否则自动找最新 checkpoint-XXXX
    ckpts = []
    for name in os.listdir(model_dir):
        if name.startswith("checkpoint-"):
            full = os.path.join(model_dir, name)
            if os.path.isdir(full):
                ckpts.append(full)

    if not ckpts:
        raise RuntimeError(f"No model weights found in {model_dir}")

    ckpts.sort(key=lambda x: int(x.split("-")[-1]))
    return ckpts[-1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--use_safetensors", action="store_true")
    parser.add_argument("--device", type=str, default=None)

    # generation
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--max_source_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=1)

    # input options（互不冲突）
    parser.add_argument("--input", type=str, default=None,
                        help="Single input sentence")
    parser.add_argument("--input_text", type=str, default=None,
                        help="Text file, one sentence per line")
    parser.add_argument("--input_jsonl", type=str, default=None,
                        help="JSONL input file")
    parser.add_argument("--source_key", type=str, default="source")

    # output options
    parser.add_argument("--output_text", type=str, default=None)
    parser.add_argument("--output_jsonl", type=str, default=None)
    parser.add_argument("--prediction_key", type=str, default="prediction")

    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    # -------- device --------
    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    # -------- load model --------
    load_dir = find_model_dir(args.model_dir)
    print(f"[info] Loading model from: {load_dir}")

    tokenizer = AutoTokenizer.from_pretrained(load_dir, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        load_dir,
        use_safetensors=args.use_safetensors
    ).to(device)
    model.eval()

    # -------- load inputs --------
    inputs = []

    if args.input is not None:
        inputs = [args.input]

    elif args.input_text is not None:
        with open(args.input_text, "r", encoding="utf-8") as f:
            inputs = [l.strip() for l in f if l.strip()]

    elif args.input_jsonl is not None:
        data = []
        with open(args.input_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        inputs = [x[args.source_key] for x in data]

    else:
        raise ValueError("Must specify one of --input / --input_text / --input_jsonl")

    # -------- inference --------
    outputs = []

    for i in range(0, len(inputs), args.batch_size):
        batch = inputs[i:i + args.batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_source_len,
        ).to(device)

        with torch.no_grad():
            gen = model.generate(
                **enc,
                num_beams=args.beam,
                max_new_tokens=args.max_new_tokens,
            )

        pred = tokenizer.batch_decode(gen, skip_special_tokens=True)
        outputs.extend(pred)

    # -------- output --------
    if args.output_text is not None:
        with open(args.output_text, "w", encoding="utf-8") as f:
            for s in outputs:
                f.write(s + "\n")

    if args.output_jsonl is not None:
        assert args.input_jsonl is not None
        with open(args.input_jsonl, "r", encoding="utf-8") as f:
            data = [json.loads(l) for l in f if l.strip()]
        for x, p in zip(data, outputs):
            x[args.prediction_key] = p
        with open(args.output_jsonl, "w", encoding="utf-8") as f:
            for x in data:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")

    if args.verbose or args.input is not None:
        for src, pred in zip(inputs, outputs):
            print("SRC :", src)
            print("PRED:", pred)
            print()

if __name__ == "__main__":
    main()
