#!/usr/bin/env python3
"""Phase D parity harness：C++ 前端 vs 生产前端黄金输出（corpus.jsonl）+ cn2an 独立对照。"""
import json
import subprocess

BIN = "/home/chengda/playground/luxtts.cpp/src/build/luxtts-cli"
MODELS = "/home/chengda/playground/luxtts.cpp/models"


def cpp_dump_ids(text):
    out = subprocess.run([BIN, "--models", MODELS, "--dump-tokens", text],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith("ids ("):
            return [int(x) for x in line.split(":", 1)[1].split()]
    return None


# --- 前端 token parity ---
corpus = [json.loads(l) for l in open(f"{MODELS}/frontend/corpus.jsonl", encoding="utf-8")]
match = 0
for d in corpus:
    ids = cpp_dump_ids(d["text"])
    golden = d["token_ids"]
    ok = ids == golden
    match += ok
    print(f"{'✓' if ok else '✗'} {d['text'][:38]}")
    if not ok and ids is not None:
        for i, (g, c) in enumerate(zip(golden, ids)):
            if g != c:
                print(f"    first diff @{i}: golden={g} cpp={c}  (len {len(golden)} vs {len(ids)})")
                break
        else:
            print(f"    prefix equal, length {len(golden)} vs {len(ids)}")
    elif ids is None:
        print("    C++ 无输出")
print(f"frontend parity: {match}/{len(corpus)}")

# --- cn2an parity ---
from cn2an import transform

cases = [
    "2026年12月31日", "3-5元", "百分之87", "3/4分数", "零下3摄氏度", "128.5元",
    "2027年1月1日0点5分", "第1名", "13812345678", "abc@example.com",
    "温度3摄氏度，风速5米/秒，湿度87%。", "现在是2026年12月31日下午3点15分，一共花费128.5元。",
    "USB 3.0 接口支持最高 5Gbps 的传输速率。", "银行年利率2.75%，存1万元一年利息275元。",
    "系统将于2027年1月1日0点5分进行维护，预计持续30分钟。",
]
cn_match = 0
for c in cases:
    py = transform(c, "an2cn")
    cpp = subprocess.run([BIN, "--cn2an", c], capture_output=True, text=True).stdout.strip()
    ok = py == cpp
    cn_match += ok
    print(f"{'✓' if ok else '✗'} {c[:40]}")
    if not ok:
        print(f"    py : {py}")
        print(f"    cpp: {cpp}")
print(f"cn2an parity: {cn_match}/{len(cases)}")