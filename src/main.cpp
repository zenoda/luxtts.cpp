// luxtts.cpp CLI：流水线联调 + 试听（Phase E 起合成逻辑归 Pipeline，服务与 CLI 共用）。
//
// 模式：
//   --text TEXT --out F.wav        全链路（前端→合成）
//   --tokens tokens.bin --out F.wav  token 直入（联调）
//   --dump-tokens TEXT             前端 token dump（parity 对照）
//   --cn2an TEXT / --en-normalize TEXT  前端组件独立 parity
//
// 生产参数固定（num_step=4/t_shift=0.9/guidance=3.0/speed=1.3/seed=42）——Pipeline 内固化。

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "english.h"
#include "frontend.h"
#include "pipeline.h"

namespace {

std::vector<int64_t> load_tokens(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("无法打开 " + path);
    constexpr size_t magic_len = 9;  // "MATETOKS1"
    char magic[10] = {};
    f.read(magic, magic_len);
    if (std::memcmp(magic, "MATETOKS1", magic_len) != 0) throw std::runtime_error("tokens.bin magic 不符");
    uint32_t n = 0;
    f.read(reinterpret_cast<char *>(&n), 4);
    std::vector<int32_t> ids(n);
    f.read(reinterpret_cast<char *>(ids.data()), 4 * n);
    std::vector<int64_t> out(n);
    for (uint32_t i = 0; i < n; ++i) out[i] = ids[i];
    return out;
}

void write_wav_f32(const std::string & path, const float * x, size_t n, int sr) {
    std::ofstream f(path, std::ios::binary);
    const uint32_t data_bytes = uint32_t(n) * 4;
    auto wr = [&](const void * p, size_t s) { f.write(static_cast<const char *>(p), s); };
    auto u32 = [&](uint32_t v) { wr(&v, 4); };
    wr("RIFF", 4); u32(36 + data_bytes); wr("WAVE", 4);
    wr("fmt ", 4); u32(16);
    const uint16_t fmt = 3, ch = 1, bits = 32;  // IEEE float
    wr(&fmt, 2); wr(&ch, 2); u32(uint32_t(sr));
    const uint32_t byte_rate = uint32_t(sr) * 4;
    wr(&byte_rate, 4);
    const uint16_t ba = 4;
    wr(&ba, 2); wr(&bits, 2);
    wr("data", 4); u32(data_bytes);
    wr(x, data_bytes);
}

}  // namespace

int main(int argc, char ** argv) {
    std::string models = "/home/chengda/playground/luxtts.cpp/models";
    std::string tokens_path, out_path, text, dump_text, cn2an_text, en_normalize_text, espeak_data;
    int threads = 8;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return argv[++i]; };
        if (a == "--models") models = next();
        else if (a == "--tokens") tokens_path = next();
        else if (a == "--text") text = next();
        else if (a == "--out") out_path = next();
        else if (a == "--threads") threads = std::atoi(next());
        else if (a == "--espeak-data") espeak_data = next();
        else if (a == "--dump-tokens") dump_text = next();
        else if (a == "--cn2an") cn2an_text = next();
        else if (a == "--en-normalize") en_normalize_text = next();
        else { std::fprintf(stderr, "未知参数 %s\n", a.c_str()); return 2; }
    }
    if (espeak_data.empty()) espeak_data = models + "/../third_party/piper-phonemize/espeak-ng-data";

    // 组件级 parity 调试
    if (!en_normalize_text.empty()) {
        std::printf("%s\n", luxtts::en::normalize(en_normalize_text).c_str());
        return 0;
    }
    if (!cn2an_text.empty()) {
        std::printf("%s\n", luxtts::Frontend::cn2an_an2cn(cn2an_text).c_str());
        return 0;
    }
    if (!dump_text.empty()) {
        luxtts::en::phonemize_init(espeak_data);
        auto fe = luxtts::Frontend::load(models + "/frontend");
        auto toks = fe.text_to_tokens(dump_text);
        auto ids = fe.text_to_token_ids(dump_text);
        std::printf("tokens (%zu):\n", toks.size());
        for (size_t i = 0; i < toks.size(); ++i) {
            std::printf("  %3zu %-6s id=%d\n", i, toks[i].c_str(), i < ids.size() ? ids[i] : -1);
        }
        std::printf("ids (%zu):", ids.size());
        for (int32_t id : ids) std::printf(" %d", id);
        std::printf("\n");
        return 0;
    }

    if (tokens_path.empty() && text.empty()) {
        std::fprintf(stderr, "需要 --tokens tokens.bin 或 --text 文本\n");
        return 2;
    }

    try {
        luxtts::Pipeline pl;
        pl.load(models, espeak_data, threads);
        luxtts::PipelineStats st;
        std::vector<float> pcm;
        if (!tokens_path.empty()) {
            pcm = pl.synthesize_tokens(load_tokens(tokens_path), &st);
        } else {
            pcm = pl.synthesize(text, &st);
        }
        const double dur = pcm.size() / 24000.0;
        std::printf("T_cond=%lld T_out=%lld pcm=%zu (%.2fs @24kHz) synth=%.2fs RTF=%.3f\n",
                    (long long)st.T_cond, (long long)st.T_out, pcm.size(), dur, st.seconds,
                    dur > 0 ? st.seconds / dur : 0.0);
        if (out_path.empty()) out_path = "/home/chengda/playground/luxtts.cpp/out_cli.wav";
        write_wav_f32(out_path, pcm.data(), pcm.size(), 24000);
        std::printf("wrote %s\n", out_path.c_str());
    } catch (const std::exception & e) {
        std::fprintf(stderr, "错误: %s\n", e.what());
        return 1;
    }
    return 0;
}