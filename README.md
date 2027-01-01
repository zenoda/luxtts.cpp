# luxtts.cpp

A C++ reimplementation of [LuxTTS](https://huggingface.co/YatharthS/LuxTTS) text-to-speech — **zero Python/PyTorch runtime dependency**.

[LuxTTS](https://github.com/ysharma3501/LuxTTS) is a lightweight ZipVoice-based TTS (4-step distilled flow matching + Vocos/linacodec vocoder, Apache 2.0). `luxtts.cpp` ports the full production pipeline to native C++ with ONNX Runtime: same voice, same semantics, no Python at runtime.

## Features

- Zero-shot voice cloning from a few seconds of reference audio (+ fixed transcript)
- Chinese and English (espeak-ng frontend for English)
- 24 kHz mono output; streaming HTTP service
- CPU-only — no GPU needed (RTF ≈ 0.3 on a 16-thread server CPU)
- Wire-compatible with the reference LuxTTS Python service (drop-in replacement)

## Pipeline

```
text
  → frontend: cn2an number normalization, dictionary segmentation + tone sandhi,
    pypinyin syllable→initial/final tokens; English: EnglishTextNormalizer + espeak-ng
  → text_encoder: duration-prediction formula + per-frame token-embedding gather
  → anchor-based flow-matching sampler (4 steps, CFG guidance embedding in fm_decoder)
  → vocoder (24 kHz direct path) + C++ ISTFT
  → HTTP: GET /tts_stream · POST /tts · GET /healthz
```

## Build

Requirements: CMake ≥ 3.20, C++20 compiler (GCC ≥ 11 / clang ≥ 16), ONNX Runtime C++ library, piper-phonemize (espeak-ng).

```sh
# third_party/ layout:
#   third_party/onnxruntime-linux-x64-<ver>/   (official ORT release)
#   third_party/piper-phonemize/{lib,include,espeak-ng-data}
cd src
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Binaries: `luxtts-cli` (synthesis from text or dumped tokens; parity/debug modes) and `luxtts-server` (HTTP service, self-contained `$ORIGIN/../lib` RPATH).

## Model assets

Runtime assets live in `models/` (not in this repo):

| File | Source |
|---|---|
| `text_encoder_prod.onnx`, `fm_decoder.onnx` | exported from the LuxTTS checkpoint (`export/export_prod.py`, `fm_decoder.onnx` ships with the LuxTTS repo) |
| `vocoder_front.onnx` | exported from `vocoder/vocos.bin` (`export/vocoder_export.py`) |
| `prompt.bin` | reference-audio encoding, frozen offline (`export/encode_prompt.py`) |
| `frontend/` | pypinyin/jieba dictionaries, syllable→token map, token table (`export/convert_dicts.py`) |

The `export/` scripts run at build time only (Python + torch); the runtime is pure C++.

## Service

```sh
PORT=9013 THREADS=16 MODELS_DIR=... ESPEAK_DATA=... ./build/luxtts-server
# GET  /tts_stream?text=...  → int16 PCM 24 kHz
# POST /tts {"text": "..."}  → WAV
# GET  /healthz
```

A systemd unit template ships as `luxtts.cpp.service`.

## Verification

- Frontend token parity vs the reference Python frontend: 18/20 corpus sentences exact (2 known jieba-HMM segmentation divergences)
- English normalizer fuzz: 342/342 exact vs `inflect`
- Graph pipeline vs torch reference (same seed): waveform corr = 1.00000000, lengths exact
- ASR loopback: verbatim-correct on production sentences

See `docs/REPORT.md` for the full research and migration record.

## License

Apache 2.0 (this code). Model assets: LuxTTS/ZipVoice are Apache 2.0. espeak-ng (via piper-phonemize) is GPL; pypinyin/jieba/cn2an/inflect data carry their own licenses.