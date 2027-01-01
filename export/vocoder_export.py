#!/usr/bin/env python3
"""Phase B：LuxTTS 声码器 24k 直出路径导出 ONNX（vocoder_front.onnx）。

结构等价性已由 M2.5 变体 A 验证（同 seed vs 生产 merged48k→24k：corr=0.999861）：
  mel [B,100,L] → backbone → feat [B,T',512] → head.out Linear(512→1026)
  → transpose [B,1026,T'] → chunk(2)：前 513=log 幅度、后 513=相位
  → mag=clip(exp(mag), max=1e2) → re=mag*cos(p)、im=mag*sin(p)
C++ 侧只需：ORT(vocoder_front.onnx) → re/im → ISTFT（周期 hann/n_fft=1024/hop=256/win=1024/center=True）→ 24k PCM。

parity 验证：ORT + numpy ISTFT vs torch head+ISTFT 全路径（同 mel 输入），阈值 max|diff| < 1e-3。
"""
import sys

sys.path.insert(0, "/home/chengda/LuxTTS")
import torch.jit as _jit

if not hasattr(_jit, "script"):
    _jit.script = _jit._script.script
if not hasattr(_jit, "trace"):
    _jit.trace = _jit._trace.trace

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.utils.parametrize as _pz  # noqa: F401  (确保 parametrize 可用)

MODEL_DIR = "/home/chengda/luxtts-models"
OUT_DIR = "/home/chengda/playground/luxtts.cpp/models"
REF_WAV = "/home/chengda/mate-services/asset/zero_shot_prompt.wav"

from linacodec.vocoder.vocos import Vocos
from torch.nn.utils import parametrize
from zipvoice.utils.feature import VocosFbank

# --- 加载 vocos（与 load_models_cpu 同款） ---
vocos = Vocos.from_hparams(f"{MODEL_DIR}/vocoder/config.yaml").eval()
parametrize.remove_parametrizations(vocos.upsampler.upsample_layers[0], "weight")
parametrize.remove_parametrizations(vocos.upsampler.upsample_layers[1], "weight")
vocos.load_state_dict(torch.load(f"{MODEL_DIR}/vocoder/vocos.bin", map_location=torch.device("cpu")))
vocos.eval()
print(f"vocos loaded: head.n_fft={vocos.head.istft.n_fft} hop={vocos.head.istft.hop_length} "
      f"win={vocos.head.istft.win_length} padding={vocos.head.istft.padding}")


class VocoderFront(nn.Module):
    """mel → (re, im)：backbone + head 线性层 + 幅度/相位分解（ISTFT 留给 C++）。"""

    def __init__(self, v):
        super().__init__()
        self.backbone = v.backbone
        self.out = v.head.out

    def forward(self, mel):
        feat = self.backbone(mel)            # [B, T', 512]
        x = self.out(feat).transpose(1, 2)   # [B, 1026, T']
        mag, p = x.chunk(2, dim=1)           # 各 [B, 513, T']
        mag = torch.clip(torch.exp(mag), max=1e2)
        return mag * torch.cos(p), mag * torch.sin(p)


front = VocoderFront(vocos).eval()

# --- 测试 mel：参考音频过 VocosFbank（与生产 prompt 编码同源） ---
wav, sr = sf.read(REF_WAV, dtype="float32")
wav_t = torch.from_numpy(wav).unsqueeze(0)
mel = VocosFbank().extract(wav_t, sampling_rate=sr)
if mel.dim() == 2:
    mel = mel.unsqueeze(0)
mel = mel.transpose(1, 2)  # extract 返回 [B, L, 100]；backbone 要 [B, 100, L]（decode 的 permute 约定）
print(f"mel shape: {tuple(mel.shape)}")

# --- 导出 ---
onnx_path = f"{OUT_DIR}/vocoder_front.onnx"
torch.onnx.export(
    front, (mel,), onnx_path,
    input_names=["mel"], output_names=["re", "im"],
    dynamic_axes={"mel": {2: "L"}, "re": {2: "T"}, "im": {2: "T"}},
    opset_version=17, dynamo=False,
)
import os
print(f"exported: {onnx_path} ({os.path.getsize(onnx_path)/2**20:.1f} MB)")

# --- parity：ORT + numpy ISTFT vs torch 全路径 ---
import onnxruntime as ort

so = ort.SessionOptions()
so.intra_op_num_threads = 8
sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
re_o, im_o = sess.run(None, {"mel": mel.numpy()})

with torch.no_grad():
    wav_torch = vocos.head(vocos.backbone(mel)).squeeze().numpy()


def istft_np(re, im, n_fft=1024, hop=256):
    """torch.istft(center=True) 等价 numpy 实现（周期 hann、窗包络归一、两端裁剪 n_fft//2）。"""
    spec = (re + 1j * im).astype(np.complex128)          # [B, 513, T]
    T = spec.shape[-1]
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)  # 周期 hann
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


wav_np_raw = istft_np(re_o, im_o).ravel()  # B=1，拉平

n = min(len(wav_torch), len(wav_np_raw))
d = np.abs(wav_torch[:n] - wav_np_raw[:n])  # 两侧都不 clamp，比较原始波形
corr = np.corrcoef(wav_torch[:n], wav_np_raw[:n])[0, 1]
print(f"长度: torch={len(wav_torch)} numpy_ort={len(wav_np_raw)}")
print(f"parity: max|diff|={d.max():.2e} mean|diff|={d.mean():.2e} corr={corr:.8f}")
print("PASS" if d.max() < 1e-3 else "FAIL")

sf.write(f"{OUT_DIR}/parity_vocoder.wav", wav_torch[:n].astype(np.float32), 24000)
sf.write(f"{OUT_DIR}/parity_vocoder_ort.wav", wav_np_raw[:n].astype(np.float32), 24000)
print(f"试听对照: {OUT_DIR}/parity_vocoder.wav (torch) vs parity_vocoder_ort.wav (ORT+numpy ISTFT)")