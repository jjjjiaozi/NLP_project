import argparse
import json
import os
from pathlib import Path

import sentencepiece as spm


def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def extract_pair(obj):
    for s_key, t_key in [("zh", "en"), ("source", "target"), ("src", "tgt"), ("chinese", "english"), ("cn", "en")]:
        if s_key in obj and t_key in obj:
            return str(obj[s_key]), str(obj[t_key])
    str_fields = [v for v in obj.values() if isinstance(v, str)]
    if len(str_fields) >= 2:
        return str_fields[0], str_fields[1]
    raise KeyError(f"Cannot find pair keys in {obj.keys()}")


def dump_text(jsonl_paths, out_txt, which: str):
    with open(out_txt, "w", encoding="utf-8") as w:
        for p in jsonl_paths:
            for obj in read_jsonl(p):
                zh, en = extract_pair(obj)
                w.write((zh if which == "src" else en).replace("\n", " ").strip() + "\n")


def train_spm(input_txt: str, model_prefix: str, vocab_size: int, character_coverage: float = 0.9995):
    # Ensure special IDs match our code assumptions:
    # pad=0, unk=1, bos=2, eos=3
    spm.SentencePieceTrainer.train(
        input=input_txt,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        character_coverage=character_coverage,
        model_type="unigram",
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        user_defined_symbols=[],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--valid_jsonl", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--vocab_size", type=int, default=16000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_txt = out_dir / "src_corpus.txt"
    tgt_txt = out_dir / "tgt_corpus.txt"
    dump_text([args.train_jsonl, args.valid_jsonl], str(src_txt), "src")
    dump_text([args.train_jsonl, args.valid_jsonl], str(tgt_txt), "tgt")

    train_spm(str(src_txt), str(out_dir / "src"), args.vocab_size)
    train_spm(str(tgt_txt), str(out_dir / "tgt"), args.vocab_size)

    # optional cleanup
    # src_txt.unlink(); tgt_txt.unlink()

    print("Saved:", out_dir / "src.model", out_dir / "tgt.model")


if __name__ == "__main__":
    main()
