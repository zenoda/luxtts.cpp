// luxtts.cpp pipeline: text -> 24kHz PCM (production LuxTTS semantics, pure C++).
//
// Composition: frontend (frontend.h) + text_encoder.onnx + anchor-based
// flow-matching sampler x N steps (fm_decoder.onnx) + permute/0.1 +
// vocoder_front.onnx + C++ ISTFT + clamp + volume matching.
// Reference implementation: ysharma3501/LuxTTS zipvoice/onnx_modeling.py
// (sample / generate_cpu); parity verified — see docs/ARCHITECTURE.md.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "frontend.h"

namespace luxtts {

struct PipelineStats {
    int64_t T_cond = 0;
    int64_t T_out = 0;
    double seconds = 0;  // synthesis time (excludes load)
};

class Pipeline {
public:
    // Load: models_dir (prompt.bin / text_encoder_prod.onnx / fm_decoder.onnx /
    // vocoder_front.onnx / frontend/), espeak_data_dir (piper-phonemize data
    // for the English frontend path), ORT intra-op threads.
    void load(const std::string & models_dir, const std::string & espeak_data_dir, int threads);

    // Production semantics: text -> float32 mono PCM @24kHz (clamp + volume
    // matching applied)
    std::vector<float> synthesize(const std::string & text, PipelineStats * stats = nullptr);

    // Direct token-id input (CLI --tokens debug path; production uses synthesize)
    std::vector<float> synthesize_tokens(const std::vector<int64_t> & token_ids,
                                         PipelineStats * stats = nullptr);

    const Frontend & frontend() const { return fe_; }

    ~Pipeline();
    Pipeline();
    Pipeline(Pipeline &&) noexcept;
    Pipeline &operator=(Pipeline &&) noexcept;
    Pipeline(const Pipeline &) = delete;
    Pipeline &operator=(const Pipeline &) = delete;

private:
    Frontend fe_;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace luxtts