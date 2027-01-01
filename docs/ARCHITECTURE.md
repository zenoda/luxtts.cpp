# Architecture

This document describes how `luxtts.cpp` works, why each piece is shaped the
way it is, and the verification record behind it. (The project's internal
research journal predates this document; its conclusions live here.)

## Overview

Goal: run the full LuxTTS production pipeline natively — no Python/PyTorch at
runtime — with a service protocol wire-compatible with the reference
`luxtts_server.py` (drop-in replacement).

```
text
  → frontend: cn2an number normalization, dictionary segmentation + tone sandhi,
    pypinyin syllable → initial/final tokens; English: EnglishTextNormalizer
    + espeak-ng phonemes
  → text_encoder_prod.onnx: production duration formula + per-frame
    token-embedding gather            [1, L, 100]
  → anchor-based flow-matching sampler, 4 steps (fm_decoder.onnx, CFG
    guidance embedded inside the graph)
  → crop prompt region → permute → ×10
  → vocoder_front.onnx: mel → (re, im)   [1, 1026, T']
  → C++ ISTFT (periodic Hann, n_fft=1024, hop=256, center) → 24 kHz PCM
  → clamp(-1, 1) + volume matching (prompt rms)
```

Reference implementation: [ysharma3501/LuxTTS](https://github.com/ysharma3501/LuxTTS)
(`zipvoice/onnx_modeling.py` — `sample` / `generate_cpu`). Every component
below was ported against that reference and parity-checked.

## Runtime components

### 1. Frontend (`src/frontend.cpp`, `src/english.cpp`)

Chinese path, mirroring the Python `EmiliaTokenizer`:

1. `map_punctuations` replacement table;
2. segment classification (`get_segment`): zh (U+4E00–9FA5) / en (ASCII letters)
   / `<>`pinyin / `[]`tag / other, with segment merging;
3. `cn2an.transform(text, "an2cn")` port — six ordered passes: range
   (`3-5元` → 三到五元), date (year digits read digit-by-digit, month/day as
   values), fraction (3/4 → 四分之三), percent, celsius (℃ → 摄氏度), bare
   numbers; full-width → half-width preprocessing;
4. segmentation: max-match over the dumped dictionary (pypinyin phrase keys
   47k ∪ jieba words 349k);
5. readings: phrase dictionary → per-char single dictionary; then in-segment
   tone sandhi (`_third_tone` consecutive-third-tone rule, `_bu` 不, `_yi` 一);
6. `separate_pinyin` split: initial + `0` / toned final; invalid TONE3 passes
   through verbatim;
7. `tokens.txt` mapping, OOV tokens skipped (as in Python).

English path: full port of `EnglishTextNormalizer.normalize` (20-abbreviation
whole-word expansion + ordered number rules with the year special cases for
1000 < n < 3000, including `inflect` group=2/zero="oh" behavior), then
espeak-ng phonemes via piper-phonemize (same upstream library as the Python
golden output).

Dictionaries are build-time dumps (`export/convert_dicts.py`), including
`POLYPHONE_FIXES` (`export/polophone_fixes.json`): the default pypinyin
dictionary misreads 查查 as zhāzhā; the production system overrides it, and
the dumped dictionaries reproduce the production behavior (查查 → cha2 cha2).

### 2. text_encoder_prod.onnx (`export/export_prod.py`)

The official bundled `text_encoder.onnx` uses a different duration formula:

| | formula | long sentence |
|---|---|---|
| official wrapper | `ceil(pl/ptl × (ptl+tl)/speed)` | 822 frames |
| production (`ratio_duration`) | `pl + ceil(pl/ptl × tl/speed)` | 897 frames |

The difference changes length and prosody, so the encoder was re-exported
with the production formula (structure otherwise identical to the official
`OnnxTextModel`, plus a `features_len` scalar output). Everything else in the
official wrapper was verified equivalent to production: text_condition
construction (repeat-gather ≡ production gather), padding_mask semantics.

### 3. Anchor-based flow-matching sampler (`src/pipeline.cpp`)

4 steps, timesteps `t' = t_shift·t / (1 + (t_shift−1)·t)` with t_shift=0.9,
guidance_scale=3.0 (consumed as an embedding inside fm_decoder), speed=1.3.
Per step, with the network velocity `v`:

```
x1_pred = x + (1 − t)·v          # prediction of the clean endpoint
x0_pred = x − t·v                # prediction of the noise start
x ← (1 − t_next)·x0_pred + t_next·x1_pred    (anchor interpolation)
final step: x ← x1_pred          # snap to the clean prediction
```

This is *not* a standard Euler step — the anchor interpolation is what the
LuxTTS/ZipVoice distilled sampler does, and it matters: see Related work for
the A/B evidence (standard Euler on the same weights produced audible
artifacts).

### 4. Vocoder: 24 kHz direct path (`export/vocoder_export.py`)

`vocoder_front.onnx` = Vocos backbone + `head.out` Linear(512→1026) +
magnitude/phase split (`exp`/`clip`/`cos`/`sin` → re/im). ISTFT stays in C++
(periodic Hann, n_fft=1024, hop=256, win=1024, center crop, window-envelope
normalization — equivalent to `torch.istft`; verified against numpy/torch to
float32 rounding level).

The production model also carries a 48 kHz machine (linacodec upsampler +
head_48k) whose output is resampled back to 24 kHz. It contributes nothing
audible at the 24 kHz delivery point: native 24 kHz vs production
merged-48k→24k measures corr = 0.999861 (everything above 12 kHz is removed
by the resampler's anti-aliasing filter anyway). The C++ path therefore uses
the direct 24 kHz head only.

### 5. Frozen prompt (`export/encode_prompt.py` → `models/prompt.bin`)

The reference-audio encoding (mel features ×0.1, rms, prompt tokens, length)
is computed once at build time and frozen into `prompt.bin`. The runtime does
no mel extraction and needs no Whisper/transcriber. The cloned voice is
whatever `--ref-wav`/`--ref-text` you encode; volume matching scales output
by `prompt_rms/0.1` when `prompt_rms < 0.1` (generate_cpu semantics).

**Conditioning strength (`--rms`) is a loudness knob.** `rms_norm` only boosts
quiet audio (never attenuates), so a quiet reference recording with the default
`--rms 0.01` gets no boost: the prompt features stay weak, and the model's
output can be quiet and uneven — collapsing to near-silence mid-sentence.
Raising `--rms` (0.2–0.4) scales the prompt features up and produces louder,
even speech. The frozen `prompt_rms` (the original recording's rms) drives the
volume-matching scale independently of `--rms`.

### 6. HTTP server (`src/server.cpp`)

Protocol-compatible with the reference Python service: `GET /tts_stream`
(int16 PCM 24 kHz), `POST /tts` (WAV), `GET /healthz`. Minimal
dependency-free HTTP/1.1, serialized synthesis (conversational traffic is
naturally serial). No auth/TLS — trusted-network deployment.

## Semantics notes

- **Seed**: production LuxTTS runs unseeded — every request is an independent
  random take (users accept different deliveries of the same text). The C++
  CLI/server default to seed 42 for reproducibility. The goal is
  *distribution equivalence*, not bit-exactness: C++-vs-production waveform
  correlation ≈ 0 between takes is expected and not a bug; lengths match
  exactly.
- **Platform independence**: ORT dispatches CPU features at runtime; verified
  waveform-equivalent (corr = 1.000000, same seed) between a server-class CPU
  and an old laptop without AVX2.

## Verification record

| Check | Reference | Result |
|---|---|---|
| Frontend token parity | Python frontend golden corpus (20 sentences, `corpus.jsonl`) | **18/20** exact (2 known divergences below) |
| cn2an parity | `cn2an.transform(an2cn)` | **15/15** exact |
| English normalizer fuzz | `EnglishTextNormalizer` (inflect-based) | **342/342** exact (years 1900–2100, random integers, mixed content) |
| Graph pipeline vs torch | same seed 42, production formula | **corr = 1.00000000**, max\|diff\| ~2e-4 (vocos path), lengths exact vs production (6.08 s / 1.83 s) |
| Vocoder export | torch head+ISTFT full path | max\|diff\| = **5.8e-06** (float32 rounding level) |
| ASR loopback | production sentences | verbatim-correct (incl. 3点15分 — the case that breaks sherpa-onnx) |
| Cross-platform | same seed, two CPU generations | corr = **1.000000** |

### Known frontend divergences (2/20)

Both are jieba-HMM segmentation quirks that dictionary max-match cannot
reproduce; acoustic impact is one tone difference in rare contexts:

1. 他一个人一本书 — jieba's HMM creates a 人一 segment (yielding yi1 at
   segment end); the C++ path segments 人|一本 (yi4).
2. $128.5 — jieba keeps 点五 in one segment (three dian2 in a row); the C++
   path splits them (dian3).

## Known limitations

- The two frontend divergences above.
- CPU-only by design. RTF ≈ 0.3 on a 16-thread server CPU; ≈ 2–3 on an old
  dual-core laptop (offline/batch use, not real-time).
- The HTTP server is intentionally minimal: no auth/TLS, no chunked streaming
  (whole-response Content-Length; clients re-chunk for playback), serialized
  synthesis.
- fm_decoder runs at B=1 without a padding_mask input — verified equivalent
  to production's mask behavior at batch size 1.

## Related work

[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) natively supports
ZipVoice (the model family LuxTTS belongs to) with an official int8 distill
model and a 24 kHz Vocos ONNX. It was evaluated as the cheapest path (option
"sherpa as-is") and A/B-tested against the native pipeline:

- **Runs**: zero-shot cloning with the production reference audio works;
  RTF 0.5–0.9 on CPU (int8).
- **Frontend gaps**: no Chinese number normalization (digits silently
  dropped — fixed by caller-side pre-normalization); lexicon data error for
  查查 (zh0 a1 = zhāzhā → 扎扎; fixed by lexicon override).
- **Quality gate failed**: all sherpa-pipeline outputs contain a consistent
  artifact — silent gaps followed by high-frequency noise bursts (5–8 kHz,
  rms up to 0.14, vs breathing-level ≤ 0.007 in the LuxTTS pipeline); ASR
  mishears 3点15分 as 3点时五分. User audition: "a bit bad".
- **Decisive control experiment**: the *same* fp32 ONNX weights (identical
  I/O signature and token vocabulary as the sherpa int8 model — same lineage)
  through the *LuxTTS* pipeline (anchor sampler + pypinyin/jieba frontend +
  torch vocos) → perfect output, RTF 0.32. Weights innocent; the sherpa
  pipeline (standard Euler sampler the prime suspect, frontend/vocoder also
  implicated) is the cause.

That is why this project is a full native port instead of a sherpa-onnx
integration.

## Model assets

| File | Produced by |
|---|---|
| `text_encoder_prod.onnx` | `export/export_prod.py` (production formula re-export) |
| `fm_decoder.onnx` | copied from the LuxTTS checkpoint (ships with HF `YatharthS/LuxTTS`) |
| `vocoder_front.onnx` | `export/vocoder_export.py` (from `vocoder/vocos.bin`) |
| `prompt.bin` | `export/encode_prompt.py` (your reference audio + transcript) |
| `frontend/` | `export/convert_dicts.py` (dictionaries + golden corpus) |

## Attribution

- [LuxTTS](https://github.com/ysharma3501/LuxTTS) / [ZipVoice](https://github.com/k2-fsa/ZipVoice) — model & reference implementation, Apache 2.0
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) — MIT
- [piper-phonemize](https://github.com/csukuangfj/piper-phonemize) / [espeak-ng](https://github.com/espeak-ng/espeak-ng) — GPL-3.0 (English frontend phonemization)
- pypinyin / jieba / cn2an / inflect — frontend reference behavior and dictionary data; see their respective licenses