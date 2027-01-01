#!/usr/bin/env python3
"""Frontend token parity: C++ frontend vs the reference Python frontend
golden output (models/frontend/corpus.jsonl, produced by export/convert_dicts.py).

Informational: 2 known jieba-HMM divergences are expected on the default corpus
(documented in docs/ARCHITECTURE.md). Requires the frontend dictionaries
(models/frontend/) — run export/convert_dicts.py first.

Env/args:
  LUXTTS_CLI / --bin      luxtts-cli binary (default src/build/luxtts-cli)
  LUXTTS_MODELS / --models  models dir (default models)
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--bin", default=os.environ.get("LUXTTS_CLI", str(REPO / "src" / "build" / "luxtts-cli")))
parser.add_argument("--models", default=os.environ.get("LUXTTS_MODELS", str(REPO / "models")))
args = parser.parse_args()


def cpp_dump_ids(text):
    out = subprocess.run([args.bin, "--models", args.models, "--dump-tokens", text],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith("ids ("):
            return [int(x) for x in line.split(":", 1)[1].split()]
    return None


corpus = [json.loads(l) for l in open(f"{args.models}/frontend/corpus.jsonl", encoding="utf-8")]
match = 0
for d in corpus:
    ids = cpp_dump_ids(d["text"])
    golden = d["token_ids"]
    ok = ids == golden
    match += ok
    print(f"{'OK ' if ok else 'FAIL'} {d['text'][:38]}")
    if not ok and ids is not None:
        for i, (g, c) in enumerate(zip(golden, ids)):
            if g != c:
                print(f"    first diff @{i}: golden={g} cpp={c}  (len {len(golden)} vs {len(ids)})")
                break
        else:
            print(f"    prefix equal, length {len(golden)} vs {len(ids)}")
    elif ids is None:
        print("    no C++ output")
print(f"frontend parity: {match}/{len(corpus)}")