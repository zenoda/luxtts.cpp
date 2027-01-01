#!/usr/bin/env bash
# Populate third_party/ with the two build dependencies:
#
#   1. ONNX Runtime C++  — official release tarball (pinned version)
#   2. piper-phonemize   — built from source at a pinned tag (C API), plus
#      espeak-ng data from the sherpa-onnx tts-models release
#
# Usage:
#   scripts/fetch_third_party.sh
#
# Env overrides:
#   ORT_VERSION       ONNX Runtime release (default 1.32.0)
#   PIPER_REF         piper-phonemize git tag (default v1.5.9)
#   THIRD_PARTY_DIR   output directory (default <repo>/third_party)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
THIRD="${THIRD_PARTY_DIR:-$ROOT/third_party}"
ORT_VERSION="${ORT_VERSION:-1.32.0}"
PIPER_REF="${PIPER_REF:-v1.5.9}"
ESPEAK_DATA_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/espeak-ng-data.tar.bz2"

mkdir -p "$THIRD"

# --- 1. ONNX Runtime ----------------------------------------------------------
ORT_DIR="$THIRD/onnxruntime-linux-x64-$ORT_VERSION"
if [ -f "$ORT_DIR/lib/libonnxruntime.so" ]; then
    echo "[ort] already present: $ORT_DIR"
else
    echo "[ort] downloading onnxruntime $ORT_VERSION ..."
    tgz=$(mktemp)
    curl -fL --retry 3 -o "$tgz" \
        "https://github.com/microsoft/onnxruntime/releases/download/v$ORT_VERSION/onnxruntime-linux-x64-$ORT_VERSION.tgz"
    tar -xzf "$tgz" -C "$THIRD"
    rm -f "$tgz"
    echo "[ort] done: $ORT_DIR"
fi

# --- 2. piper-phonemize (built from source) -----------------------------------
PIPER_OUT="$THIRD/piper-phonemize"
if [ -f "$PIPER_OUT/lib/libpiper_phonemize_core.so" ]; then
    echo "[piper] already present: $PIPER_OUT"
else
    src=$(mktemp -d)
    git clone --depth 1 --branch "$PIPER_REF" https://github.com/csukuangfj/piper-phonemize "$src/repo"
    cmake -S "$src/repo" -B "$src/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
    cmake --build "$src/build" -j --target piper_phonemize_core
    so=$(find "$src/build" -name 'libpiper_phonemize_core.so*' | head -1)
    if [ -z "$so" ]; then
        echo "error: piper-phonemize build produced no shared library" >&2
        exit 1
    fi
    mkdir -p "$PIPER_OUT/lib" "$PIPER_OUT/include"
    cp "$so" "$PIPER_OUT/lib/"
    cp "$src/repo/src/c-api.h" "$PIPER_OUT/include/"
    rm -rf "$src"
    echo "[piper] built $PIPER_REF -> $PIPER_OUT"
fi

# --- 3. espeak-ng data ---------------------------------------------------------
if [ -f "$PIPER_OUT/espeak-ng-data/phontab" ]; then
    echo "[espeak-data] already present: $PIPER_OUT/espeak-ng-data"
else
    echo "[espeak-data] downloading ..."
    curl -fL --retry 3 "$ESPEAK_DATA_URL" | tar xj -C "$PIPER_OUT"
    echo "[espeak-data] done: $PIPER_OUT/espeak-ng-data"
fi

echo "third_party ready: $THIRD"