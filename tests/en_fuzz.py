#!/usr/bin/env python3
"""English normalizer fuzz: C++ --en-normalize vs the reference
EnglishTextNormalizer (ysharma3501/LuxTTS zipvoice/tokenizer/normalizer.py),
full number range + year special cases + mixed content.

Strict: exits non-zero on any mismatch. No model assets needed (CI-friendly).
Requires: a LuxTTS clone (LUXTTS_SRC or --luxtts-src, default ../LuxTTS) and
          pip install inflect cn2an

Env/args:
  LUXTTS_CLI / --bin       luxtts-cli binary (default src/build/luxtts-cli)
  LUXTTS_SRC / --luxtts-src  LuxTTS clone (default ../LuxTTS)
"""
import argparse
import os
import random
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--bin", default=os.environ.get("LUXTTS_CLI", str(REPO / "src" / "build" / "luxtts-cli")))
parser.add_argument("--luxtts-src", default=os.environ.get("LUXTTS_SRC", str(REPO.parent / "LuxTTS")))
args = parser.parse_args()

if not Path(args.luxtts_src).is_dir():
    sys.exit(f"error: LuxTTS clone not found at {args.luxtts_src} — clone github.com/ysharma3501/LuxTTS "
             "or set LUXTTS_SRC/--luxtts-src")
sys.path.insert(0, args.luxtts_src)
from zipvoice.tokenizer.normalizer import EnglishTextNormalizer

en = EnglishTextNormalizer()

cases = []
# full year range (_expand_number special-case region) + regular integers + boundaries
cases += [f"in {y}" for y in range(1900, 2101)]
cases += [f"in {y}" for y in (1000, 1001, 1100, 2000, 2001, 2009, 2010, 2099, 2100, 2999, 3000, 999, 100)]
cases += [f"number {n}" for n in (0, 1, 5, 13, 21, 99, 100, 101, 123, 890, 999, 1000, 1001,
                                   1100, 2026, 3000, 10000, 100000, 1000000, 12345, 999999)]
random.seed(42)
cases += [f"value {random.randint(0, 10**6)}" for _ in range(60)]
cases += [f"value {random.randint(1000, 3000)}" for _ in range(40)]  # year special-case region
# mixed content
cases += ["the 21st century", "3/4 cup", "$128.5", "87%", "1,234,567", "£50", "in 2026, $3.5 million"]

bad = 0
for c in cases:
    py = en.normalize(c)
    cpp = subprocess.run([args.bin, "--en-normalize", c], capture_output=True, text=True).stdout.rstrip("\n")
    if py != cpp:
        bad += 1
        if bad <= 10:
            print(f"FAIL {c!r}\n    py : {py!r}\n    cpp: {cpp!r}")
print(f"en normalize fuzz: {len(cases) - bad}/{len(cases)}")
sys.exit(0 if bad == 0 else 1)