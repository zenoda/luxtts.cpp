#!/usr/bin/env python3
"""测试句 tokens dump → tokens.bin（C++ CLI 联调桥；Phase D 前端移植后由 C++ 自产 tokens）。

用法：dump_tokens.py [文本] [输出路径]
格式 MATETOKS1：magic(8) | u32 n | i32 ids[]
"""
import struct
import sys

sys.path.insert(0, "/home/chengda/LuxTTS")
import torch.jit as _jit

if not hasattr(_jit, "script"):
    _jit.script = _jit._script.script
if not hasattr(_jit, "trace"):
    _jit.trace = _jit._trace.trace

from zipvoice.tokenizer.tokenizer import EmiliaTokenizer

TEXT = sys.argv[1] if len(sys.argv) > 1 else "现在是二零二六年十二月三十一日下午三点十五分，一共花费一百二十八点五元。"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/chengda/playground/luxtts.cpp/models/tokens.bin"

tok = EmiliaTokenizer(token_file="/home/chengda/luxtts-models/tokens.txt")
ids = tok.texts_to_token_ids([TEXT])[0]
print(f"tokens ({len(ids)}): {TEXT}")

with open(OUT, "wb") as fh:
    fh.write(b"MATETOKS1")
    fh.write(struct.pack("<I", len(ids)))
    fh.write(struct.pack(f"<{len(ids)}i", *ids))
print(f"wrote {OUT}")