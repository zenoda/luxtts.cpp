#!/usr/bin/env python3
"""Freeze the reference-prompt encoding into prompt.bin (build-time Python;
the C++ runtime loads it directly — zero runtime dependencies).

Reproduces the production process_audio semantics (LuxTTS.encode_prompt):
  librosa load @24kHz/duration=5 -> rms_norm(target_rms) -> VocosFbank
  mel x0.1 + tokens of the fixed reference transcript.

The voice you hear at synthesis time is the voice of --ref-wav; the reference
transcript (--ref-text) must match it. Re-run this script with a different
reference audio to clone a different voice.

--rms (target_rms) controls conditioning strength, i.e. output loudness:
rms_norm only boosts quiet audio (never attenuates), so if the reference
recording is quiet (measured rms below --rms), the prompt features get scaled
up and the model generates louder, more even speech. Quiet reference + low
--rms yields weak conditioning -> quiet output that can collapse mid-sentence.
The reference implementation's README suggests ~0.01; raise it (0.2-0.4) for
quiet references. The frozen prompt_rms (original recording rms) drives the
output volume-matching scale independently of --rms.

Format MATEPROMPT1: magic(11) | u32 feat_L | u32 feat_mels | f32 rms |
                   u32 n_tokens | i32 tokens[] | f32 features[L*mels]

Usage:
  python3 export/encode_prompt.py --ref-wav REF.wav --ref-text "transcript of REF.wav" \
      [--rms 0.01] [--luxtts-src PATH] [--model-dir PATH] [--out FILE]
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
parser.add_argument("--rms", type=float, default=0.01,
                    help="target_rms / conditioning strength — raise for quiet references (default 0.01)")
args = parser.parse_args()

sys.path.insert(0, args.luxtts_src)
import torch.jit as _jit

# torch >= 2.16 moved torch.jit.script/trace internals; LuxTTS imports still expect them
if not hasattr(_jit, "script"):
    _jit.script = _jit._script.script
if not hasattr(_jit, "trace"):
    _jit.trace = _jit._trace.trace

import torch

# torch >= 2.6: torch.load defaults to weights_only=True, and a map_location with
# device index clashes with tagged storage in checkpoints — normalize both.
_orig_torch_load = torch.load


def _load_compat(*a, **k):
    k["weights_only"] = False
    ml = k.get("map_location")
    if isinstance(ml, torch.device):
        k["map_location"] = ml.type
    return _orig_torch_load(*a, **k)


torch.load = _load_compat

import numpy as np
import torch as _t
import zipvoice.modeling_utils as _mu

# transcriber stub with the fixed reference transcript (production behavior)
_mu.pipeline = lambda *a, **k: (lambda x: {"text": args.ref_text})
from zipvoice.modeling_utils import load_models_gpu, process_audio

# device="cpu" + explicit model dir: offline-friendly (upstream load_models_cpu
# hardcodes snapshot_download and ignores the path argument)
model, feature_extractor, vocos, tokenizer, transcriber = load_models_gpu(str(args.model_dir), device="cpu")

prompt = process_audio(args.ref_wav, transcriber, tokenizer, feature_extractor,
                       _t.device("cpu"), target_rms=args.rms, duration=5)
prompt_tokens, prompt_features_lens, prompt_features, prompt_rms = prompt

# normalize to 2D [L, mels] (B=1; x0.1 already applied inside process_audio)
f = prompt_features.squeeze(0).numpy() if prompt_features.dim() == 3 else prompt_features.numpy()
f = np.ascontiguousarray(f, dtype=np.float32)
t = list(prompt_tokens[0])
rms = float(prompt_rms)
print(f"target_rms={args.rms} prompt_features {tuple(prompt_features.shape)} -> {f.shape}, "
      f"tokens={len(t)}, rms={rms:.6f}")

with open(args.out, "wb") as fh:
    fh.write(b"MATEPROMPT1")
    fh.write(struct.pack("<II", f.shape[0], f.shape[1]))
    fh.write(struct.pack("<f", rms))
    fh.write(struct.pack("<I", len(t)))
    fh.write(struct.pack(f"<{len(t)}i", *t))
    fh.write(f.tobytes())
print(f"wrote {args.out}")