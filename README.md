# luxtts.cpp

**English | [简体中文](README.zh-CN.md)**

A C++ reimplementation of [LuxTTS](https://huggingface.co/YatharthS/LuxTTS) text-to-speech — **zero Python/PyTorch runtime dependency**.

[![CI](https://github.com/zenoda/luxtts.cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/zenoda/luxtts.cpp/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

[LuxTTS](https://github.com/ysharma3501/LuxTTS) is a lightweight ZipVoice-based TTS (4-step distilled flow matching + Vocos vocoder, Apache 2.0). `luxtts.cpp` ports the full production pipeline to native C++ with ONNX Runtime: same voice, same semantics, no Python at runtime.

## Demo

Synthesized on CPU with the zero-shot reference voice; 24 kHz mono. Click to play/download:

| Language | Sample | Text |
|---|---|---|
| 中文 | [demo/zh.wav](demo/zh.wav) | 现在是2027年1月1日中午12点30分，欢迎使用纯C++实现的文本转语音引擎。 |
| English | [demo/en.wav](demo/en.wav) | Hello, this is a text to speech engine running on a plain CPU. It needs no Python at all. |

## Features

- Zero-shot voice cloning from a few seconds of reference audio (+ fixed transcript)
- Chinese and English (espeak-ng frontend for English)
- 24 kHz mono output; HTTP service wire-compatible with the reference LuxTTS Python service (drop-in replacement)
- CPU-only — no GPU needed (RTF ≈ 0.3 on a 16-thread server CPU; ≈ 2–3 on an old laptop — fine for offline/batch use)
- Verified against the reference implementation: frontend token parity, normalizer fuzz parity, waveform correlation 1.0 vs the torch pipeline (same seed), ASR loopback correctness

## How it works

```
text
  → frontend: cn2an number normalization, dictionary segmentation + tone sandhi,
    pypinyin syllable→initial/final tokens; English: EnglishTextNormalizer + espeak-ng
  → text_encoder_prod.onnx: production duration formula + per-frame token-embedding gather
  → anchor-based flow-matching sampler (4 steps, CFG guidance embedding in fm_decoder)
  → vocoder_front.onnx (24 kHz direct path) + C++ ISTFT
  → HTTP: GET /tts_stream · POST /tts · GET /healthz
```

Details, design decisions and the full verification record: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

Requirements: Linux x86-64, CMake ≥ 3.20, C++20 compiler (GCC ≥ 11 / clang ≥ 16), curl/git. Model export additionally needs Python 3 with torch (build-time only).

```sh
# 1. Third-party build dependencies:
#    ONNX Runtime 1.32.0 (official release) + piper-phonemize v1.5.9 (built
#    from source) + espeak-ng data
./scripts/fetch_third_party.sh

# 2. Build
cmake -S src -B src/build -DCMAKE_BUILD_TYPE=Release
cmake --build src/build -j
# -> src/build/luxtts-cli, src/build/luxtts-server
```

### Model assets (build-time only)

Runtime assets live in `models/` (not in this repo). **Fast path — prebuilt package**: download the packaged runtime files (no Python/torch needed):

```sh
modelscope download --model zenoda/luxtts.cpp-models --local-dir models
```

— then jump to [Run](#run). To produce the assets yourself instead (different LuxTTS version, inspecting the pipeline, customizing dictionaries/voice), use the export scripts below — Python + torch are needed at this step only; the runtime is pure C++:

```sh
pip install -r export/requirements.txt
git clone https://github.com/ysharma3501/LuxTTS          # reference code (zipvoice package)
hf download YatharthS/LuxTTS --local-dir models/luxtts   # checkpoint (~1 GB)
# Mainland China mirror:
#   modelscope download --model hf/YatharthS-LuxTTS --local-dir models/luxtts

# Frontend dictionaries + golden corpus -> models/frontend/
python3 export/convert_dicts.py

# Reference audio for your voice (3–10 s, clean speech) + its exact transcript:
REF=your_reference.wav; TXT="exact transcript of the reference audio"

python3 export/export_prod.py    --ref-wav $REF --ref-text "$TXT"  # text_encoder_prod.onnx (+ copies fm_decoder.onnx)
python3 export/vocoder_export.py --ref-wav $REF                    # vocoder_front.onnx (parity-checked)
python3 export/encode_prompt.py  --ref-wav $REF --ref-text "$TXT"  # prompt.bin — the cloned voice
```

What ends up in `models/` (~0.5 GB, all runtime-consumed):

| File | Size | Purpose | Produced by |
|---|---|---|---|
| `text_encoder_prod.onnx` | ~17 MB | text encoder (production duration formula) | `export/export_prod.py` |
| `fm_decoder.onnx` | ~455 MB | flow-matching decoder (4-step anchor sampler) | copied from the LuxTTS checkpoint |
| `vocoder_front.onnx` | ~52 MB | vocoder front: mel → magnitude/phase (self-contained) | `export/vocoder_export.py` |
| `prompt.bin` | ~0.2 MB | frozen reference-voice encoding | `export/encode_prompt.py` |
| `frontend/phrases.tsv` | ~1.2 MB | phrase → per-char readings (47k entries) | `export/convert_dicts.py` |
| `frontend/singles.tsv` | ~0.4 MB | single char → reading (44k entries) | `export/convert_dicts.py` |
| `frontend/syllables.tsv` | ~17 KB | TONE3 syllable → initial/final token split (precomputed) | `export/convert_dicts.py` |
| `frontend/tokens.txt` | ~3 KB | token vocabulary (~360 entries) | copied from the checkpoint |
| `frontend/jieba_words.txt` | ~3.4 MB | segmentation word list (349k entries) | `export/convert_dicts.py` |

`export/convert_dicts.py` also emits `frontend/corpus.jsonl` — a golden corpus for tests (used only by `tests/parity_harness.py`), not loaded at runtime. The espeak-ng data for the English frontend is **not** under `models/` — configure it via `ESPEAK_DATA` / `--espeak-data`.

Defaults for `--luxtts-src` (LuxTTS clone, `../LuxTTS`) and `--model-dir` (checkpoint, `models/luxtts`) can be overridden per script or via `LUXTTS_SRC` / `LUXTTS_MODEL_DIR`. The voice itself is covered in [Voice cloning](#voice-cloning).

### Run

```sh
# CLI (writes float32 WAV + RTF stats)
./src/build/luxtts-cli --models models --text "你好，世界。" --out hello.wav

# HTTP service (run from the repo root, or set MODELS_DIR/ESPEAK_DATA explicitly)
./src/build/luxtts-server
```

## Voice cloning

The voice is the timbre of your reference audio — LuxTTS is zero-shot: no training, no fine-tuning; a few seconds of reference audio is enough.

`prompt.bin` is a frozen offline encoding of the reference audio (mel features + prompt tokens + loudness). The pure-C++ runtime only reads it; all encoding happens in `export/encode_prompt.py` (build-time Python).

```sh
# 1. Reference audio: 3–10 s of clean, consistent speech + its exact transcript
# 2. Encode (seconds, CPU only; the first 5 s of the reference are used)
python3 export/encode_prompt.py --ref-wav voice.wav --ref-text "exact transcript of voice.wav" --rms 0.3

# 3. CLI and server now synthesize in that voice
./src/build/luxtts-cli --models models --text "any text" --out out.wav
```

**To change the voice**, re-run the encoding with a different `--ref-wav` / `--ref-text` — no model re-export, no rebuild, no GPU.

Notes:

- The transcript must match the audio exactly; misalignment degrades the cloned timbre.
- The reference carries over its style, range and loudness. A quiet recording yields quiet output — raise `--rms` (0.2–0.4) to compensate; the default `0.01` gives weak, uneven speech on quiet references (details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)).
- One voice per deployment: the HTTP protocol carries no per-request voice parameter (same as the reference service); switching voices means re-encoding + restarting the service.

## Fixing mispronunciations

Readings come from the dumped frontend dictionaries (pypinyin-based). When a word is read wrong — polyphones are the common case — add a fix and regenerate:

1. Add the word (or a single character) to `export/polophone_fixes.json`, one reading per character:

```json
{
  "查查": [["chá"], ["cha"]],
  "嚼": [["jiáo"]],
  "东西": [["dōng"], ["xi"]]
}
```

   Toned readings (ā á ǎ à …) set tones 1–4 explicitly; an untoned reading (e.g. `xi`) is neutral tone (5).

2. Regenerate the dictionaries — required, because the runtime only reads the dumped files:

```sh
python3 export/convert_dicts.py
```

3. No rebuild needed: restart the server (the CLI picks changes up automatically). Verify with:

```sh
./src/build/luxtts-cli --models models --dump-tokens "查查"
```

The file ships with the production 查查 fix already applied — the default pypinyin dictionary misreads it as zhāzhā.

## HTTP API

| Endpoint | Response |
|---|---|
| `GET /tts_stream?text=...` | int16 PCM, 24 kHz mono (`audio/x-pcm`) |
| `POST /tts` `{"text": "..."}` | WAV (1ch/16bit/24kHz) |
| `GET /healthz` | `{"ok":true,...}` |

Env: `PORT` (default 9014), `MODELS_DIR` (default `models`), `ESPEAK_DATA` (default `third_party/piper-phonemize/espeak-ng-data`), `THREADS` (default 16). The protocol matches the reference `luxtts_server.py`, so existing clients swap in without changes. Synthesis is serialized (conversational traffic is naturally serial). The server has no auth/TLS — run it on a trusted network or behind a reverse proxy.

A systemd unit template ships as [luxtts.cpp.service](luxtts.cpp.service) (adjust paths, then `systemctl enable --now`). `cmake --install <prefix>` lays out `bin/` + `lib/` with a self-contained `$ORIGIN/../lib` RPATH.

## Verification

- Frontend token parity vs the reference Python frontend: **18/20** corpus sentences exact (2 known jieba-HMM segmentation divergences, documented)
- Chinese number normalization (cn2an) parity: **15/15** exact
- English normalizer fuzz: **342/342** exact vs `inflect`-based reference
- Graph pipeline vs torch reference (same seed): waveform **corr = 1.00000000**, lengths exact (production duration formula)
- Vocoder export parity: max|diff| = 5.8e-06 (float32 rounding level)
- ASR loopback: verbatim-correct on production sentences; waveform-equivalent across platforms

Run the parity tests yourself: [tests/](tests/) (CI runs the two model-free strict checks on every push).

## Project layout

```
src/        C++ runtime: frontend, pipeline, CLI, HTTP server (CMake)
export/     build-time Python: dictionary dump, ONNX exports, prompt encoding
tests/      parity harnesses (frontend tokens, cn2an, English normalizer)
scripts/    third_party fetch script (ONNX Runtime, piper-phonemize, espeak-ng data)
docs/       ARCHITECTURE.md (+ 简体中文) — design & verification record
demo/       sample audio
models/     runtime assets (generated, not committed — see Quick start)
third_party/  build dependencies (fetched, not committed)
```

## Related work

[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) natively supports ZipVoice (the family LuxTTS belongs to) with an official int8 distill model. We A/B-tested it: standard Euler sampling + its frontend produced audible artifacts (high-frequency noise bursts, wrong readings for polyphones whose lexicon entries are wrong) where the LuxTTS pipeline is clean — see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#related-work). That comparison is why this project is a full native port rather than a sherpa-onnx integration.

## License

- This code: **Apache 2.0** (see [LICENSE](LICENSE)).
- The runtime binary links [piper-phonemize](https://github.com/csukuangfj/piper-phonemize) (**GPL-3.0**, which statically bundles [espeak-ng](https://github.com/espeak-ng/espeak-ng), GPL-3.0). Distributing that binary therefore carries GPL obligations for the linked component; building from source for internal use is unaffected.
- Model assets: LuxTTS / ZipVoice are **Apache 2.0**.
- Frontend dictionary data derives from pypinyin / jieba / cn2an / inflect — those projects carry their own licenses.