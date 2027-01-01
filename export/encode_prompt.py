#!/usr/bin/env python3
"""固化生产 prompt 编码 → prompt.bin（构建期 Python；运行期 C++ 直接加载，零依赖）。

复刻 process_audio 生产语义（LuxTTS.encode_prompt）：
  librosa 24k/duration=5 加载 → rms_norm(target_rms=0.01) → VocosFbank mel ×0.1
  + 固定转写「希望你以后能够做的比我还好呦。」的 tokens（生产 transcriber stub）。

格式 MATEPROMPT1：magic(10) | u32 feat_L | u32 feat_mels | f32 rms | u32 n_tokens | i32 tokens[] | f32 features[L*mels]
"""
import struct
import sys

sys.path.insert(0, "/home/chengda/LuxTTS")
import torch.jit as _jit

if not hasattr(_jit, "script"):
    _jit.script = _jit._script.script
if not hasattr(_jit, "trace"):
    _jit.trace = _jit._trace.trace

import numpy as np
import zipvoice.modeling_utils as _mu

_mu.pipeline = lambda *a, **k: (lambda x: {"text": "希望你以后能够做的比我还好呦。"})
from zipvoice.luxvoice import LuxTTS

OUT = "/home/chengda/playground/luxtts.cpp/models/prompt.bin"
REF = "/home/chengda/mate-services/asset/zero_shot_prompt.wav"

lux = LuxTTS(model_path="/home/chengda/luxtts-models", device="cpu", threads=16)
prompt = lux.encode_prompt(REF, duration=5, rms=0.01)

feat = prompt["prompt_features"]
toks = prompt["prompt_tokens"]
rms = float(prompt["prompt_rms"])
# 归一成 2D [L, mels]（B=1；×0.1 已含在 encode_prompt 内）
f = feat.squeeze(0).numpy() if feat.dim() == 3 else feat.numpy()
f = np.ascontiguousarray(f, dtype=np.float32)
t = list(toks[0])
print(f"prompt_features {tuple(feat.shape)} -> {f.shape}, tokens={len(t)}, rms={rms:.6f}")

with open(OUT, "wb") as fh:
    fh.write(b"MATEPROMPT1")
    fh.write(struct.pack("<II", f.shape[0], f.shape[1]))
    fh.write(struct.pack("<f", rms))
    fh.write(struct.pack("<I", len(t)))
    fh.write(struct.pack(f"<{len(t)}i", *t))
    fh.write(f.tobytes())
print(f"wrote {OUT}")