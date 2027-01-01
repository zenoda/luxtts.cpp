#!/usr/bin/env python3
"""Export the production-formula text encoder (text_encoder_prod.onnx) and
verify it against the torch generate() reference.

Why a re-export (empirically established 2027-01-01): the official bundled
text_encoder.onnx uses a different duration formula —
    features_len = ceil(pl/ptl × (ptl+tl)/speed)     ← no +pl, tokens_len from cat
while the production torch path (ZipVoiceDistill.sample -> ratio_duration) uses
    L = pl + ceil(pl/ptl × tl/speed)                 ← +pl, tl counts text tokens only
which changes length/prosody (822 vs 897 frames on a long sentence).

Everything else in the official wrapper matches production (verified):
  - text_condition construction (repeat each of the first S embed rows
    token_dur times + pad row for the remainder) ≡ production gather;
  - padding_mask True only on the last row; fm_decoder at B=1 treats the mask
    as all-False ≡ no mask (the bundled fm_decoder.onnx has no padding_mask
    input; behavior-equivalent, kept as-is).

This script: clone the official OnnxTextModel structure with the production
formula + an extra features_len scalar output; verification = graph pipeline
(seed 42) vs torch generate() (seed 42) waveform comparison.

Usage:
  python3 export/export_prod.py --ref-wav REF.wav --ref-text "transcript of REF.wav" \
      [--luxtts-src PATH] [--model-dir PATH] [--out DIR]
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--luxtts-src", default=os.environ.get("LUXTTS_SRC", str(REPO.parent / "LuxTTS")),
                    help="path to a LuxTTS clone (github.com/ysharma3501/LuxTTS)")
parser.add_argument("--model-dir", default=os.environ.get("LUXTTS_MODEL_DIR", str(REPO / "models" / "luxtts")),
                    help="LuxTTS checkpoint dir (HF YatharthS/LuxTTS)")
parser.add_argument("--out", default=str(REPO / "models"), help="output directory (default models/)")
parser.add_argument("--ref-wav", required=True, help="reference audio wav (for verification)")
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
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
import zipvoice.modeling_utils as _mu

# transcriber stub with the fixed reference transcript (matches production behavior)
_mu.pipeline = lambda *a, **k: (lambda x: {"text": args.ref_text})
from zipvoice.modeling_utils import generate, load_models_gpu, process_audio

MODEL = Path(args.model_dir)
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

TEXTS = [
    "现在是二零二六年十二月三十一日下午三点十五分，一共花费一百二十八点五元。",
    "好的，我马上为您处理。",
]


class OnnxTextModelProd(nn.Module):
    """Official OnnxTextModel structure + production duration formula (ratio_duration)."""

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

        # production formula (ratio_duration): L = pl + ceil(pl/ptl × tl/speed)
        # (official bundled version: ceil(pl/ptl × (ptl+tl)/speed) — no +pl and uses cat length, different semantics)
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
    # fm_decoder.onnx ships with the checkpoint — copy it into models/ once
    if not (OUT / "fm_decoder.onnx").exists():
        shutil.copy(MODEL / "fm_decoder.onnx", OUT / "fm_decoder.onnx")
        print(f"copied fm_decoder.onnx from checkpoint -> {OUT}")

    model, feature_extractor, vocos, tokenizer, transcriber = load_models_gpu(str(MODEL), device="cpu")
    model = model.cpu().eval()
    vocos = vocos.cpu().eval()

    # --- export ---
    text_model = OnnxTextModelProd(model).eval()
    with torch.no_grad():
        dummy_tokens = torch.ones(1, 66, dtype=torch.long)
        dummy_prompt = torch.ones(1, 29, dtype=torch.long)
        torch.onnx.export(
            text_model,
            (dummy_tokens, dummy_prompt, torch.tensor([326]), torch.tensor(1.3)),
            str(OUT / "text_encoder_prod.onnx"),
            input_names=["tokens", "prompt_tokens", "prompt_features_len", "speed"],
            output_names=["text_condition", "features_len"],
            dynamic_axes={"tokens": {1: "T"}, "prompt_tokens": {1: "P"},
                          "text_condition": {1: "L"}},
            opset_version=17, dynamo=False,
        )
    print(f"exported text_encoder_prod.onnx: {os.path.getsize(OUT / 'text_encoder_prod.onnx') / 2**20:.1f} MB")

    # --- verification: graph pipeline (seed 42) vs torch generate() (seed 42) ---
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    sess = ort.InferenceSession(str(OUT / "text_encoder_prod.onnx"), so, providers=["CPUExecutionProvider"])
    sess_fm = ort.InferenceSession(str(OUT / "fm_decoder.onnx"), so, providers=["CPUExecutionProvider"])

    prompt = process_audio(args.ref_wav, transcriber, tokenizer, feature_extractor, torch.device("cpu"),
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
        # text graph
        tc_np, fl_np = sess.run(None, {
            "tokens": tok_arr, "prompt_tokens": pt_arr,
            "prompt_features_len": np.array([pl], dtype=np.int64), "speed": speed_arr,
        })
        L = int(fl_np.reshape(-1)[0])
        text_condition = torch.from_numpy(tc_np)  # [1, L, 100]
        # speech_condition = pad(pf, up to L)
        speech_condition = torch.nn.functional.pad(pf, (0, 0, 0, L - pl))
        # anchor sampling (seed 42; fm uses the bundled fm_decoder.onnx — B=1 ≡ production padding_mask)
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
            a48 = wav.numpy().squeeze()  # production semantics: squeeze all dims
            a24 = torchaudio.functional.resample(torch.from_numpy(a48), 48000, 24000).numpy()
        # compare against torch generate() (seed 42)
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
        print(f"    graph: {len(a24) / 24000:.3f}s | torch: {len(ref24) / 24000:.3f}s")
        print(f"    parity: max|diff|={d.max():.2e} mean={d.mean():.2e} corr={corr:.8f}")
        sf.write(str(OUT / f"verify_prod_{idx}.wav"), a24.astype(np.float32), 24000)


if __name__ == "__main__":
    main()