#!/usr/bin/env python3
"""Dump a synthesis sentence's tokens to tokens.bin (C++ CLI --tokens debug
bridge; since the Phase-D frontend port the C++ produces tokens itself).

Format MATETOKS1: magic(9) | u32 n | i32 ids[]

Usage:
  python3 export/dump_tokens.py [TEXT] [--out FILE] [--model-dir PATH] [--luxtts-src PATH]
"""
import argparse
import os
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("text", nargs="?",
                    default="现在是二零二六年十二月三十一日下午三点十五分，一共花费一百二十八点五元。")
parser.add_argument("--out", default=str(REPO / "models" / "tokens.bin"),
                    help="output file (default models/tokens.bin)")
parser.add_argument("--model-dir", default=os.environ.get("LUXTTS_MODEL_DIR", str(REPO / "models" / "luxtts")),
                    help="LuxTTS checkpoint dir (must contain tokens.txt)")
parser.add_argument("--luxtts-src", default=os.environ.get("LUXTTS_SRC", str(REPO.parent / "LuxTTS")),
                    help="path to a LuxTTS clone (github.com/ysharma3501/LuxTTS)")
args = parser.parse_args()

sys.path.insert(0, args.luxtts_src)
import torch.jit as _jit

# torch >= 2.16 moved torch.jit.script/trace internals; LuxTTS imports still expect them
if not hasattr(_jit, "script"):
    _jit.script = _jit._script.script
if not hasattr(_jit, "trace"):
    _jit.trace = _jit._trace.trace

from zipvoice.tokenizer.tokenizer import EmiliaTokenizer

tok = EmiliaTokenizer(token_file=str(Path(args.model_dir) / "tokens.txt"))
ids = tok.texts_to_token_ids([args.text])[0]
print(f"tokens ({len(ids)}): {args.text}")

with open(args.out, "wb") as fh:
    fh.write(b"MATETOKS1")
    fh.write(struct.pack("<I", len(ids)))
    fh.write(struct.pack(f"<{len(ids)}i", *ids))
print(f"wrote {args.out}")