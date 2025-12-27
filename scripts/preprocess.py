import argparse
import json
import re
import unicodedata
from typing import Dict, Tuple

SMART_TRANS = str.maketrans({
    "’": "'", "‘": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"',
    "\u00A0": " ",  # no-break space
    "\u2009": " ",  # thin space
    "\u202F": " ",  # narrow no-break space
    "\u200B": "",   # zero-width space
    "\u200C": "",   # zero-width non-joiner
    "\u200D": "",   # zero-width joiner
    "\uFEFF": "",   # BOM
})

WHITESPACE_RE = re.compile(r"\s+")
CONTROL_BASIC_RE = re.compile(r"[\x00-\x1F\x7F]")

def is_illegal_char(ch: str, keep_emoji: bool) -> bool:
    # Unicode category:
    # Cc: control, Cf: format, Cs: surrogate, Co: private use
    cat = unicodedata.category(ch)
    if cat in ("Cc", "Cf", "Cs", "Co"):
        return True
    # optionally drop emoji / symbols-other (So)
    # emojis are often "So"
    if (not keep_emoji) and cat == "So":
        return True
    return False

def normalize_text(s: str, keep_emoji: bool) -> Tuple[str, int]:
    """Return normalized text and number of removed characters."""
    if not isinstance(s, str):
        s = str(s)

    # 1) Unicode normalize (compatibility)
    s = unicodedata.normalize("NFKC", s)

    # 2) replace common smart quotes & weird spaces
    s = s.translate(SMART_TRANS)

    # 3) remove ASCII control characters explicitly
    s = CONTROL_BASIC_RE.sub("", s)

    # 4) remove other illegal unicode chars (Cc/Cf/Cs/Co, optional emoji)
    removed = 0
    out_chars = []
    for ch in s:
        if is_illegal_char(ch, keep_emoji=keep_emoji):
            removed += 1
            continue
        out_chars.append(ch)
    s = "".join(out_chars)

    # 5) normalize whitespace
    s = s.replace("\r", " ").replace("\n", " ")
    s = WHITESPACE_RE.sub(" ", s).strip()

    return s, removed

def truncate_by_rule(zh: str, en: str, max_zh_chars: int, max_en_words: int) -> Tuple[str, str, bool]:
    truncated = False
    if max_zh_chars > 0 and len(zh) > max_zh_chars:
        zh = zh[:max_zh_chars]
        truncated = True
    if max_en_words > 0:
        words = en.split()
        if len(words) > max_en_words:
            en = " ".join(words[:max_en_words])
            truncated = True
    return zh, en, truncated

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_jsonl", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--zh_key", default="zh")
    ap.add_argument("--en_key", default="en")
    ap.add_argument("--keep_emoji", action="store_true", help="keep emoji/symbol-other")
    ap.add_argument("--long_strategy", choices=["drop", "truncate"], default="drop")
    ap.add_argument("--max_zh_chars", type=int, default=256)
    ap.add_argument("--max_en_words", type=int, default=256)
    ap.add_argument("--min_len", type=int, default=1, help="drop if zh/en length becomes too short")

    args = ap.parse_args()

    n_in = 0
    n_out = 0
    n_dropped_long = 0
    n_truncated = 0
    n_dropped_empty = 0
    removed_chars_total = 0

    with open(args.in_jsonl, "r", encoding="utf-8") as fin, open(args.out_jsonl, "w", encoding="utf-8") as fout:
        for line in fin:
            n_in += 1
            obj = json.loads(line)

            zh_raw = obj.get(args.zh_key, "")
            en_raw = obj.get(args.en_key, "")

            zh, r1 = normalize_text(zh_raw, keep_emoji=args.keep_emoji)
            en, r2 = normalize_text(en_raw, keep_emoji=args.keep_emoji)
            removed_chars_total += (r1 + r2)

            # drop empty
            if len(zh) < args.min_len or len(en) < args.min_len:
                n_dropped_empty += 1
                continue

            too_long = (args.max_zh_chars > 0 and len(zh) > args.max_zh_chars) or \
                       (args.max_en_words > 0 and len(en.split()) > args.max_en_words)

            if too_long and args.long_strategy == "drop":
                n_dropped_long += 1
                continue

            if too_long and args.long_strategy == "truncate":
                zh, en, truncated = truncate_by_rule(zh, en, args.max_zh_chars, args.max_en_words)
                if truncated:
                    n_truncated += 1

            obj[args.zh_key] = zh
            obj[args.en_key] = en
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            n_out += 1

    print("in_lines:", n_in)
    print("out_lines:", n_out)
    print("dropped_empty:", n_dropped_empty)
    print("dropped_long:", n_dropped_long)
    print("truncated:", n_truncated)
    print("removed_chars_total:", removed_chars_total)

if __name__ == "__main__":
    main()
