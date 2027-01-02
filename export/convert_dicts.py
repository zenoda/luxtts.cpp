#!/usr/bin/env python3
"""Dump the frontend dictionaries + golden corpus (build-time Python; the C++
runtime loads the dumped data — models/frontend/).

Outputs:
  phrases.tsv    phrase -> per-char first readings (TONE3, space separated) — whole-phrase matching
  singles.tsv    char -> first reading (TONE3) — per-char fallback
  syllables.tsv  TONE3 syllable -> separate_pinyin tokens (comma separated) — precomputed initial/final split
  tokens.txt     copy of the token vocabulary (360 entries)
  jieba_words.txt  jieba dictionary words (segmentation coverage)
  corpus.jsonl   golden corpus {text, jieba_segs, token_strings, token_ids} — C++ parity baseline

Semantics (verified empirically):
  - lazy_pinyin(segs, TONE3, tone_sandhi=True, neutral_tone_with_five=True):
    per-segment conversion; tone sandhi within a segment (_third_tone / _bu /
    _yi), none across segments; first reading taken per char.
  - The dictionaries already bake in contextual sandhi for 一/不 (一起=yìqǐ,
    不是=búshì); POLYPHONE_FIXES (polophone_fixes.json) is applied on top —
    the dump reflects the fixed dictionaries.
  - tokenize_ZH: valid TONE3 (letters + 1-5) -> separate_pinyin (initial+0 /
    toned final); invalid -> pass through verbatim.

Usage:
  python3 export/convert_dicts.py [--luxtts-src PATH] [--model-dir PATH] [--out DIR]
"""
import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--luxtts-src", default=os.environ.get("LUXTTS_SRC", str(REPO.parent / "LuxTTS")),
                    help="path to a LuxTTS clone (github.com/ysharma3501/LuxTTS)")
parser.add_argument("--model-dir", default=os.environ.get("LUXTTS_MODEL_DIR", str(REPO / "models" / "luxtts")),
                    help="LuxTTS checkpoint dir (must contain tokens.txt)")
parser.add_argument("--out", default=str(REPO / "models" / "frontend"),
                    help="output directory (default models/frontend)")
args = parser.parse_args()

sys.path.insert(0, args.luxtts_src)
import torch.jit as _jit

# torch >= 2.16 moved torch.jit.script/trace internals; LuxTTS imports still expect them
if not hasattr(_jit, "script"):
    _jit.script = _jit._script.script
if not hasattr(_jit, "trace"):
    _jit.trace = _jit._trace.trace

import jieba
import pypinyin
from pypinyin import Style, lazy_pinyin, load_phrases_dict
from pypinyin.contrib.tone_convert import to_finals_tone3, to_initials

OUT_DIR = Path(args.out)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- polyphone fixes (polophone_fixes.json): applied to the pypinyin phrase
# dictionary before dumping — the dumped data reproduces production behavior ---
fixes_path = Path(__file__).resolve().parent / "polophone_fixes.json"
POLYPHONE_FIXES = {k: v for k, v in json.loads(fixes_path.read_text(encoding="utf-8")).items()
                   if not k.startswith("_")}
load_phrases_dict(POLYPHONE_FIXES)


# --- dictionary dump ---
# Sources are the engine dictionaries (pypinyin.constants), not the static
# module defaults: load_phrases_dict/load_single_dict update these copies, so
# new POLYPHONE_FIXES phrases are included in the dump (iterating the module
# defaults would silently drop them). Same format: phrase -> per-character
# readings; PINYIN_DICT keys are Unicode code points (int).
from pypinyin.constants import PHRASES_DICT as phrase_src, PINYIN_DICT as single_src


def to_tone3_seq(s: str) -> list:
    """Per-char first readings of the whole string in TONE3 (lazy_pinyin semantics, neutral -> 5)."""
    return lazy_pinyin(s, style=Style.TONE3, neutral_tone_with_five=True)


# phrases: phrase -> per-char first readings (TONE3)
with open(OUT_DIR / "phrases.tsv", "w", encoding="utf-8") as f:
    n = 0
    for phrase in phrase_src:
        try:
            seq = to_tone3_seq(phrase)
        except Exception:
            continue
        if len(seq) != len(phrase):  # skip irregular entries (non-pure-Han etc.) — C++ passes them through
            continue
        f.write(f"{phrase}\t{' '.join(seq)}\n")
        n += 1
    print(f"phrases: {n}")

# singles: char -> first reading (TONE3) — pinyin_dict keys are Unicode code points (int)
with open(OUT_DIR / "singles.tsv", "w", encoding="utf-8") as f:
    n = 0
    for code in single_src:
        ch = chr(code)
        try:
            r = to_tone3_seq(ch)
        except Exception:
            continue
        if len(r) != 1:
            continue
        f.write(f"{ch}\t{r[0]}\n")
        n += 1
    print(f"singles: {n}")

# syllable -> token precompute (separate_pinyin semantics: initial+0 / toned final, neutral_5)
syllables = set()
for fn in ("phrases.tsv", "singles.tsv"):
    for line in open(OUT_DIR / fn, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) == 2:
            syllables.update(parts[1].split())

valid = re.compile(r"^[a-zü]+[1-5]$")
with open(OUT_DIR / "syllables.tsv", "w", encoding="utf-8") as f:
    for syl in sorted(syllables):
        toks = []
        if valid.match(syl):
            ini = to_initials(syl, strict=False)
            fin = to_finals_tone3(syl, strict=False, neutral_tone_with_five=True)
            if ini:
                toks.append(ini + "0")
            if fin:
                toks.append(fin)
        f.write(f"{syl}\t{','.join(toks)}\n")
    print(f"syllables: {len(syllables)}")

# tokens.txt copy
shutil.copy(Path(args.model_dir) / "tokens.txt", OUT_DIR / "tokens.txt")

# --- jieba dictionary (segmentation coverage — 349k words, fills gaps in the pypinyin phrase dict) ---
jieba_dict = os.path.join(os.path.dirname(jieba.__file__), "dict.txt")
n = 0
with open(OUT_DIR / "jieba_words.txt", "w", encoding="utf-8") as fw, \
     open(jieba_dict, encoding="utf-8") as fr:
    for line in fr:
        fields = line.split(" ")
        # format: word freq tag (word may contain spaces — drop the trailing freq+tag fields)
        if len(fields) >= 3 and fields[-2].isdigit() and fields[-1].isalpha():
            word = " ".join(fields[:-2])
        elif len(fields) >= 2:
            word = fields[0]
        else:
            continue
        if word:
            fw.write(word + "\n")
            n += 1
print(f"jieba words: {n}")

# --- golden corpus ---
from zipvoice.tokenizer.tokenizer import EmiliaTokenizer

tok = EmiliaTokenizer(token_file=str(Path(args.model_dir) / "tokens.txt"))

CORPUS = [
    "好的，我马上为您处理。",
    "现在是2026年12月31日下午3点15分，一共花费128.5元。",
    "今天是二零二六年十二月三十一日下午三点十五分，一共花费一百二十八点五元。",
    "你去查查资料，查查字典，才能有所发现。",
    "温度3摄氏度，风速5米/秒，湿度87%。",
    "他的电话是13812345678，邮箱是 abc@example.com。",
    "第1名、第2名和第3名都已确认。",
    "我们一定一起去，看一看就明白了。",
    "不是这样的，你 misunderstood the question。",
    "这个产品的价格是$128.5，约合890元。",
    "机器学习是人工智能的一个分支领域。",
    "请帮我查一下明天的天气预报，谢谢！",
    "系统将于2027年1月1日0点5分进行维护，预计持续30分钟。",
    "他一个人一本书看了三天三夜。",
    "不但如此，反而更加严重了。",
    "一会儿去图书馆，一会儿去体育馆。",
    "I think this is a good idea, let's try it.",
    "USB 3.0 接口支持最高 5Gbps 的传输速率。",
    "你好吗？我很好，谢谢。",
    "银行年利率2.75%，存1万元一年利息275元。",
]

with open(OUT_DIR / "corpus.jsonl", "w", encoding="utf-8") as f:
    for text in CORPUS:
        segs = list(jieba.cut(text))
        token_strings = tok.texts_to_tokens([text])[0]
        token_ids = tok.texts_to_token_ids([text])[0]
        f.write(json.dumps({
            "text": text,
            "jieba_segs": segs,
            "token_strings": token_strings,
            "token_ids": token_ids,
        }, ensure_ascii=False) + "\n")
print(f"corpus: {len(CORPUS)} sentences")
print(f"dumped to {OUT_DIR}")