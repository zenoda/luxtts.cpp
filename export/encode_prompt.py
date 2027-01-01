#!/usr/bin/env python3
"""Freeze the reference-prompt encoding into prompt.bin (build-time Python;
the C++ runtime loads it directly — zero runtime dependencies).

Reproduces the production process_audio semantics (LuxTTS.encode_prompt):
  librosa load @24kHz/duration=5 -> rms_norm(target_rms=0.01) -> VocosFbank
  mel x0.1 + tokens of the fixed reference transcript.

The voice you hear at synthesis time is the voice of --ref-wav; the reference
transcript (--ref-text) must match it. Re-run this script with a different
reference audio to clone a different voice.

Format MATEPROMPT1: magic(11) | u32 feat_L | u32 feat_mels | f32 rms |
                   u32 n_tokens | i32 tokens[] | f32 features[L*mels]

Usage:
  python3 export/encode_prompt.py --ref-wav REF.wav --ref-text "transcript of REF.wav" \
      [--luxtts-src PATH] [--model-dir PATH] [--out FILE]
"""
import argparse
import os
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--luxtts-src", default=os.environ.get("LUXTTS_SRC", str(REPO.parent / "LuxTTS")),
                    help="path to a LuxTTS clone (github.com/ysharma3501/LuxTTS)")
parser.add_argument("--model-dir", default=os.environ.get("LUXTTS_MODEL_DIR", str(REPO / "models" / "luxtts")),
                    help="LuxTTS checkpoint dir")
parser.add_argument("--out", default=str(REPO / "models" / "prompt.bin"),
                    help="output file (default models/prompt.bin)")
parser.add_argument("--ref-wav", required=True, help="reference audio wav (3-10s, clean speech)")
parser.add_argument("--ref-text", required=True, help="fixed transcript of the reference audio")
args = parser.parse_args()

sys.path.insert(0, args.luxtts_src)
import torch.jit as _jit

# torch >= 2.16 moved torch.jit.script/trace internals; LuxTTS imports still expect them
if not hasattr(_jit, "script"):
    _jit.script = _jit._script.script
if not hasattr(_jit, "trace"):
    _jit.trace = _jit._trace.trace

import numpy as np
import zipvoice.modeling_utils as _mu

# transcriber stub with the fixed reference transcript (production behavior)
_mu.pipeline = lambda *a, **k: (lambda x: {"text": args.ref_text})
from zipvoice.luxvoice import LuxTTS

lux = LuxTTS(model_path=str(args.model_dir), device="cpu", threads=16)
prompt = lux.encode_prompt(args.ref_wav, duration=5, rms=0.01)

feat = prompt["prompt_features"]
toks = prompt["prompt_tokens"]
rms = float(prompt["prompt_rms"])
# normalize to 2D [L, mels] (B=1; x0.1 already applied inside encode_prompt)
f = feat.squeeze(0).numpy() if feat.dim() == 3 else feat.numpy()
f = np.ascontiguousarray(f, dtype=np.float32)
t = list(toks[0])
print(f"prompt_features {tuple(feat.shape)} -> {f.shape}, tokens={len(t)}, rms={rms:.6f}")

with open(args.out, "wb") as fh:
    fh.write(b"MATEPROMPT1")
    fh.write(struct.pack("<II", f.shape[0], f.shape[1]))
    fh.write(struct.pack("<f", rms))
    fh.write(struct.pack("<I", len(t)))
    fh.write(struct.pack(f"<{len(t)}i", *t))
    fh.write(f.tobytes())
print(f"wrote {args.out}")