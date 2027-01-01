#!/usr/bin/env python3
"""cn2an parity: C++ --cn2an vs the cn2an package (transform(text, "an2cn")).

Strict: exits non-zero on any mismatch. No model assets needed (CI-friendly).
Requires: pip install cn2an

Env/args:
  LUXTTS_CLI / --bin  luxtts-cli binary (default src/build/luxtts-cli)
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--bin", default=os.environ.get("LUXTTS_CLI", str(REPO / "src" / "build" / "luxtts-cli")))
args = parser.parse_args()

from cn2an import transform

CASES = [
    "2026年12月31日", "3-5元", "百分之87", "3/4分数", "零下3摄氏度", "128.5元",
    "2027年1月1日0点5分", "第1名", "13812345678", "abc@example.com",
    "温度3摄氏度，风速5米/秒，湿度87%。", "现在是2026年12月31日下午3点15分，一共花费128.5元。",
    "USB 3.0 接口支持最高 5Gbps 的传输速率。", "银行年利率2.75%，存1万元一年利息275元。",
    "系统将于2027年1月1日0点5分进行维护，预计持续30分钟。",
]

cn_match = 0
for c in CASES:
    py = transform(c, "an2cn")
    cpp = subprocess.run([args.bin, "--cn2an", c], capture_output=True, text=True).stdout.strip()
    ok = py == cpp
    cn_match += ok
    print(f"{'OK ' if ok else 'FAIL'} {c[:40]}")
    if not ok:
        print(f"    py : {py}")
        print(f"    cpp: {cpp}")
print(f"cn2an parity: {cn_match}/{len(CASES)}")
sys.exit(0 if cn_match == len(CASES) else 1)