#!/usr/bin/env python3
"""D-4 英文 fuzz：EnglishTextNormalizer.normalize vs C++ --en-normalize（数字全范围）。"""
import random
import subprocess
import sys

sys.path.insert(0, "/home/chengda/LuxTTS")
from zipvoice.tokenizer.normalizer import EnglishTextNormalizer

BIN = "/home/chengda/playground/luxtts.cpp/src/build/luxtts-cli"
en = EnglishTextNormalizer()

cases = []
# 年份全范围（_expand_number 特例区）+ 常规整数 + 边界
cases += [f"in {y}" for y in range(1900, 2101)]
cases += [f"in {y}" for y in (1000, 1001, 1100, 2000, 2001, 2009, 2010, 2099, 2100, 2999, 3000, 999, 100)]
cases += [f"number {n}" for n in (0, 1, 5, 13, 21, 99, 100, 101, 123, 890, 999, 1000, 1001,
                                   1100, 2026, 3000, 10000, 100000, 1000000, 12345, 999999)]
random.seed(42)
cases += [f"value {random.randint(0, 10**6)}" for _ in range(60)]
cases += [f"value {random.randint(1000, 3000)}" for _ in range(40)]  # 年份特例区
# 混排
cases += ["the 21st century", "3/4 cup", "$128.5", "87%", "1,234,567", "£50", "in 2026, $3.5 million"]

bad = 0
for c in cases:
    py = en.normalize(c)
    cpp = subprocess.run([BIN, "--en-normalize", c], capture_output=True, text=True).stdout.rstrip("\n")
    if py != cpp:
        bad += 1
        if bad <= 10:
            print(f"✗ {c!r}\n    py : {py!r}\n    cpp: {cpp!r}")
print(f"en normalize fuzz: {len(cases) - bad}/{len(cases)}")