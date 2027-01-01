// luxtts.cpp 流水线：文本 → 24kHz PCM（生产 LuxTTS 语义，纯 C++）。
//
// 组成：前端（frontend.h）+ text_encoder.onnx + 锚点采样器×N 步（fm_decoder.onnx）
//       + permute/0.1 + vocoder_front.onnx + C++ ISTFT + clamp + 音量匹配。
// 参考实现：~/LuxTTS/zipvoice/onnx_modeling.py（sample/generate_cpu）；parity 已验证（Phase C/D）。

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
    double seconds = 0;  // 合成耗时（不含加载）
};

class Pipeline {
public:
    // 加载：models_dir（prompt.bin/text_encoder.onnx/fm_decoder.onnx/vocoder_front.onnx/frontend/）
    // espeak_data_dir：piper_phonemize 数据目录（前端英文路径用）
    void load(const std::string & models_dir, const std::string & espeak_data_dir, int threads);

    // 生产语义：文本 → 24kHz float32 单声道 PCM（clamp + 音量匹配已应用）
    std::vector<float> synthesize(const std::string & text, PipelineStats * stats = nullptr);

    // token ids 直入（CLI --tokens 联调用；生产路径走 synthesize）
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