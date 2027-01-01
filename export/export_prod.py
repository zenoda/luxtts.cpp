#!/usr/bin/env python3
"""导出生产公式的 text_encoder ONNX（text_encoder_prod.onnx）+ 验证对照 torch generate()。

根因（2027-01-01 实证）：仓库自带 text_encoder.onnx 的时长公式
  features_len = ceil(pl/ptl × (ptl+tl)/speed)          ← 无 +pl、tokens_len 用 cat 长度
与生产 torch 路径（ZipVoiceDistill.sample → ratio_duration）不同：
  L = pl + ceil(pl/ptl × tl/speed)                       ← +pl、tl 仅文本 token
→ 长度/韵律差异（长句 822 vs 897 帧）。

其余语义官方包装器与生产一致（实证）：
  - text_condition 构造（embed 前 S 行各重复 token_dur 次 + pad 行填充余数）≡ 生产 gather
    （avg=L//S 每 token、末位余数 → 索引 S = pad 行）；
  - padding_mask 仅末行 True；fm_decoder B=1 时 padding_mask 全 False ≡ 无 mask（自带
    fm_decoder.onnx 无 padding_mask 输入，行为等价，沿用）。

本脚本：复制官方 OnnxTextModel 结构，公式改生产版，额外输出 features_len 标量；
验证 = 图链路（seed 42）vs torch generate()（seed 42）波形对照。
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
import torchaudio
import zipvoice.modeling_utils as _mu

# 生产固定转写（transcriber stub——与 luxtts_server.py 一致）
REF_TEXT = "希望你以后能够做的比我还好呦。"
_mu.pipeline = lambda *a, **k: (lambda x: {"text": REF_TEXT})
from zipvoice.modeling_utils import generate, load_models_gpu, process_audio

MODEL = "/home/chengda/luxtts-models"
OUT = "/home/chengda/playground/luxtts.cpp/models"
REF = "/home/chengda/mate-services/asset/zero_shot_prompt.wav"

TEXTS = [
    "现在是二零二六年十二月三十一日下午三点十五分，一共花费一百二十八点五元。",
    "好的，我马上为您处理。",
]


class OnnxTextModelProd(nn.Module):
    """官方 OnnxTextModel 结构 + 生产时长公式（ratio_duration）。"""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.embed = model.embed
        self.text_encoder = model.text_encoder
        self.pad_id = model.pad_id

    def forward(self, tokens, prompt_tokens, prompt_features_len, speed):
        cat_tokens = torch.cat([prompt_tokens, tokens], dim=1)
        cat_tokens = nn.functional.pad(cat_tokens, (0, 1), value=self.pad_id)
        tokens_len = cat_tokens.shape[1] - 1
        padding_mask = (torch.arange(tokens_len + 1) == tokens_len).unsqueeze(0)

        embed = self.embed(cat_tokens)
        embed = self.text_encoder(x=embed, t=None, padding_mask=padding_mask)

        # 生产公式（ratio_duration）：L = pl + ceil(pl/ptl × tl/speed)
        # （官方自带版：ceil(pl/ptl × (ptl+tl)/speed)——无 +pl 且用 cat 长度，语义不同）
        features_len = prompt_features_len + torch.ceil(
            (prompt_features_len / prompt_tokens.shape[1] * tokens.shape[1] / speed)
        ).to(dtype=torch.int64)

        token_dur = torch.div(features_len, tokens_len, rounding_mode="floor").to(
            dtype=torch.int64
        )
        token_dur = token_dur.reshape(())
        features_len_s = features_len.reshape(())

        text_condition = embed[:, :-1, :].unsqueeze(2).expand(-1, -1, token_dur, -1)
        text_condition = text_condition.reshape(embed.shape[0], -1, embed.shape[2])
        text_condition = torch.cat(
            [
                text_condition,
                embed[:, -1:, :].expand(-1, features_len_s - text_condition.shape[1], -1),
            ],
            dim=1,
        )
        return text_condition, features_len_s


def main():
    model, feature_extractor, vocos, tokenizer, transcriber = load_models_gpu(MODEL, device="cuda")
    model = model.cpu().eval()
    vocos = vocos.cpu().eval()

    # --- 导出 ---
    text_model = OnnxTextModelProd(model).eval()
    with torch.no_grad():
        dummy_tokens = torch.ones(1, 66, dtype=torch.long)
        dummy_prompt = torch.ones(1, 29, dtype=torch.long)
        torch.onnx.export(
            text_model,
            (dummy_tokens, dummy_prompt, torch.tensor([326]), torch.tensor(1.3)),
            f"{OUT}/text_encoder_prod.onnx",
            input_names=["tokens", "prompt_tokens", "prompt_features_len", "speed"],
            output_names=["text_condition", "features_len"],
            dynamic_axes={"tokens": {1: "T"}, "prompt_tokens": {1: "P"},
                          "text_condition": {1: "L"}},
            opset_version=17, dynamo=False,
        )
    import os
    print(f"exported text_encoder_prod.onnx: {os.path.getsize(f'{OUT}/text_encoder_prod.onnx')/2**20:.1f} MB")

    # --- 验证：图链路（seed 42）vs torch generate()（seed 42）---
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    sess = ort.InferenceSession(f"{OUT}/text_encoder_prod.onnx", so, providers=["CPUExecutionProvider"])
    sess_fm = ort.InferenceSession(f"{OUT}/fm_decoder.onnx", so, providers=["CPUExecutionProvider"])

    prompt = process_audio(REF, transcriber, tokenizer, feature_extractor, torch.device("cpu"),
                           target_rms=0.01, duration=5)
    prompt_tokens, prompt_features_lens, prompt_features, prompt_rms = prompt
    pl = int(prompt_features_lens[0])
    ptl = len(prompt_tokens[0])
    pf = prompt_features
    prm = float(prompt_rms)
    print(f"prompt: pl={pl} ptl={ptl} rms={prm:.6f}")
    pt_arr = np.array([prompt_tokens[0]], dtype=np.int64)

    for idx, text in enumerate(TEXTS):
        tokens = tokenizer.texts_to_token_ids([text])[0]
        tok_arr = np.array([tokens], dtype=np.int64)
        speed_arr = np.array(1.3, dtype=np.float32)
        # text 图
        tc_np, fl_np = sess.run(None, {
            "tokens": tok_arr, "prompt_tokens": pt_arr,
            "prompt_features_len": np.array([pl], dtype=np.int64), "speed": speed_arr,
        })
        L = int(fl_np.reshape(-1)[0])
        text_condition = torch.from_numpy(tc_np)  # [1, L, 100]
        # speech_condition = pad(pf, 至 L)
        speech_condition = torch.nn.functional.pad(pf, (0, 0, 0, L - pl))
        # 锚点采样（seed 42；fm 用自带 fm_decoder.onnx——B=1 与生产 padding_mask 等价）
        torch.manual_seed(42)
        x = torch.randn(1, L, 100)
        num_step, t_shift, guidance = 4, 0.9, 3.0
        timesteps = torch.linspace(0, 1, num_step + 1)
        timesteps = t_shift * timesteps / (1 + (t_shift - 1) * timesteps)
        with torch.no_grad():
            for step in range(num_step):
                t_cur, t_next = float(timesteps[step]), float(timesteps[step + 1])
                v_np = sess_fm.run(None, {
                    "t": np.array(t_cur, dtype=np.float32),
                    "x": x.numpy(),
                    "text_condition": text_condition.numpy(),
                    "speech_condition": speech_condition.numpy(),
                    "guidance_scale": np.array(guidance, dtype=np.float32),
                })[0]
                v = torch.from_numpy(v_np)
                x1p = x + (1.0 - t_cur) * v
                x0p = x - t_cur * v
                x = (1.0 - t_next) * x0p + t_next * x1p if step < num_step - 1 else x1p
        pred = x[:, pl:, :]
        with torch.no_grad():
            feats = pred.permute(0, 2, 1) / 0.1
            wav = vocos.decode(feats).squeeze(1).clamp(-1, 1)
            if prm < 0.1:
                wav = wav * (prm / 0.1)
            a48 = wav.numpy().squeeze()  # 生产语义：全维 squeeze
            a24 = torchaudio.functional.resample(torch.from_numpy(a48), 48000, 24000).numpy()
        # 对照 torch generate()（seed 42）
        torch.manual_seed(42)
        with torch.no_grad():
            ref_wav = generate(prompt_tokens, prompt_features_lens, prompt_features, prompt_rms,
                               text, model, vocos, tokenizer,
                               num_step=4, guidance_scale=3.0, speed=1.0, t_shift=0.9)
            ref48 = ref_wav.numpy().squeeze()
            ref24 = torchaudio.functional.resample(torch.from_numpy(ref48), 48000, 24000).numpy()
        n = min(len(a24), len(ref24))
        d = np.abs(a24[:n] - ref24[:n])
        corr = np.corrcoef(a24[:n], ref24[:n])[0, 1] if n > 1 else 0
        print(f"[{idx}] {text[:16]}... L={L} out_frames={L - pl}")
        print(f"    图链路: {len(a24)/24000:.3f}s | torch: {len(ref24)/24000:.3f}s")
        print(f"    parity: max|diff|={d.max():.2e} mean={d.mean():.2e} corr={corr:.8f}")
        sf.write(f"{OUT}/verify_prod_{idx}.wav", a24.astype(np.float32), 24000)


if __name__ == "__main__":
    main()