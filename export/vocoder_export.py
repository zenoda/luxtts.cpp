#!/usr/bin/env python3
"""Export the LuxTTS vocoder 24 kHz direct path as ONNX (vocoder_front.onnx).

Structural equivalence was established beforehand (same-seed comparison vs
production merged48k->24k: corr=0.999861):
  mel [B,100,L] -> backbone -> feat [B,T',512] -> head.out Linear(512->1026)
  -> transpose [B,1026,T'] -> chunk(2): first 513=log magnitude, last 513=phase
  -> mag=clip(exp(mag), max=1e2) -> re=mag*cos(p), im=mag*sin(p)
The C++ side then only needs: ORT(vocoder_front.onnx) -> re/im -> ISTFT
(periodic hann / n_fft=1024 / hop=256 / win=1024 / center=True) -> 24 kHz PCM.

Parity check: ORT + numpy ISTFT vs the torch head+ISTFT full path (same mel
input), threshold max|diff| < 1e-3.

Usage:
  python3 export/vocoder_export.py --ref-wav REF.wav [--luxtts-src PATH] [--model-dir PATH] [--out DIR]
"""
import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--luxtts-src", default=os.environ.get("LUXTTS_SRC", str(REPO.parent / "LuxTTS")),
                    help="path to a LuxTTS clone (github.com/ysharma3501/LuxTTS)")
parser.add_argument("--model-dir", default=os.environ.get("LUXTTS_MODEL_DIR", str(REPO / "models" / "luxtts")),
                    help="LuxTTS checkpoint dir (must contain vocoder/vocos.bin)")
parser.add_argument("--out", default=str(REPO / "models"), help="output directory (default models/)")
parser.add_argument("--ref-wav", required=True, help="reference audio wav (parity test input)")
args = parser.parse_args()

sys.path.insert(0, args.luxtts_src)
import torch.jit as _jit

# torch >= 2.16 moved torch.jit.script/trace internals; LuxTTS imports still expect them
if not hasattr(_jit, "script"):
    _jit.script = _jit._script.script
if not hasattr(_jit, "trace"):
    _jit.trace = _jit._trace.trace

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

MODEL_DIR = Path(args.model_dir)
OUT_DIR = Path(args.out)
OUT_DIR.mkdir(parents=True, exist_ok=True)

from linacodec.vocoder.vocos import Vocos
from torch.nn.utils import parametrize
from zipvoice.utils.feature import VocosFbank

# --- load vocos (same as load_models_cpu) ---
vocos = Vocos.from_hparams(str(MODEL_DIR / "vocoder" / "config.yaml")).eval()
parametrize.remove_parametrizations(vocos.upsampler.upsample_layers[0], "weight")
parametrize.remove_parametrizations(vocos.upsampler.upsample_layers[1], "weight")
vocos.load_state_dict(torch.load(str(MODEL_DIR / "vocoder" / "vocos.bin"), map_location=torch.device("cpu")))
vocos.eval()
print(f"vocos loaded: head.n_fft={vocos.head.istft.n_fft} hop={vocos.head.istft.hop_length} "
      f"win={vocos.head.istft.win_length} padding={vocos.head.istft.padding}")


class VocoderFront(nn.Module):
    """mel -> (re, im): backbone + head linear layer + magnitude/phase split (ISTFT stays in C++)."""

    def __init__(self, v):
        super().__init__()
        self.backbone = v.backbone
        self.out = v.head.out

    def forward(self, mel):
        feat = self.backbone(mel)            # [B, T', 512]
        x = self.out(feat).transpose(1, 2)   # [B, 1026, T']
        mag, p = x.chunk(2, dim=1)           # each [B, 513, T']
        mag = torch.clip(torch.exp(mag), max=1e2)
        return mag * torch.cos(p), mag * torch.sin(p)


front = VocoderFront(vocos).eval()

# --- test mel: reference audio through VocosFbank (same source as production prompt encoding) ---
wav, sr = sf.read(args.ref_wav, dtype="float32")
wav_t = torch.from_numpy(wav).unsqueeze(0)
mel = VocosFbank().extract(wav_t, sampling_rate=sr)
if mel.dim() == 2:
    mel = mel.unsqueeze(0)
mel = mel.transpose(1, 2)  # extract returns [B, L, 100]; backbone wants [B, 100, L] (decode's permute convention)
print(f"mel shape: {tuple(mel.shape)}")

# --- export ---
onnx_path = OUT_DIR / "vocoder_front.onnx"
torch.onnx.export(
    front, (mel,), str(onnx_path),
    input_names=["mel"], output_names=["re", "im"],
    dynamic_axes={"mel": {2: "L"}, "re": {2: "T"}, "im": {2: "T"}},
    opset_version=17, dynamo=False,
)
import os
print(f"exported: {onnx_path} ({os.path.getsize(onnx_path) / 2**20:.1f} MB)")

# --- parity: ORT + numpy ISTFT vs torch full path ---
import onnxruntime as ort

so = ort.SessionOptions()
so.intra_op_num_threads = 8
sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
re_o, im_o = sess.run(None, {"mel": mel.numpy()})

with torch.no_grad():
    wav_torch = vocos.head(vocos.backbone(mel)).squeeze().numpy()


def istft_np(re, im, n_fft=1024, hop=256):
    """numpy equivalent of torch.istft(center=True) (periodic hann, window-envelope normalization, n_fft//2 crop on both ends)."""
    spec = (re + 1j * im).astype(np.complex128)          # [B, 513, T]
    T = spec.shape[-1]
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)  # periodic hann
    ifft = np.fft.irfft(spec, n=n_fft, axis=-2) * window.reshape(1, -1, 1)  # [B, n_fft, T]
    out_len = (T - 1) * hop + n_fft
    y = np.zeros((ifft.shape[0], out_len))
    wenv = np.zeros(out_len)
    for t in range(T):
        s = t * hop
        y[:, s:s + n_fft] += ifft[:, :, t]
        wenv[s:s + n_fft] += window ** 2
    y /= np.maximum(wenv, 1e-11)
    pad = n_fft // 2
    return y[:, pad:out_len - pad]


wav_np_raw = istft_np(re_o, im_o).ravel()  # B=1, flatten

n = min(len(wav_torch), len(wav_np_raw))
d = np.abs(wav_torch[:n] - wav_np_raw[:n])  # no clamp on either side, compare raw waveforms
corr = np.corrcoef(wav_torch[:n], wav_np_raw[:n])[0, 1]
print(f"length: torch={len(wav_torch)} numpy_ort={len(wav_np_raw)}")
print(f"parity: max|diff|={d.max():.2e} mean|diff|={d.mean():.2e} corr={corr:.8f}")
print("PASS" if d.max() < 1e-3 else "FAIL")

sf.write(str(OUT_DIR / "parity_vocoder.wav"), wav_torch[:n].astype(np.float32), 24000)
sf.write(str(OUT_DIR / "parity_vocoder_ort.wav"), wav_np_raw[:n].astype(np.float32), 24000)
print(f"audition pair: {OUT_DIR}/parity_vocoder.wav (torch) vs parity_vocoder_ort.wav (ORT+numpy ISTFT)")