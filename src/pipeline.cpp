// luxtts.cpp pipeline implementation — semantics and parity notes in
// pipeline.h / docs/ARCHITECTURE.md.

#include "pipeline.h"

#include <onnxruntime_cxx_api.h>

#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>

#include "english.h"

namespace luxtts {

namespace {

struct PromptData {
    int L = 0, mels = 0;
    float rms = 0.f;
    std::vector<int32_t> tokens;
    std::vector<float> features;  // [L, mels] row-major, x0.1 already applied
};

PromptData load_prompt(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    char magic[12] = {};
    constexpr size_t magic_len = 11;  // "MATEPROMPT1"
    f.read(magic, magic_len);
    if (std::memcmp(magic, "MATEPROMPT1", magic_len) != 0) throw std::runtime_error("prompt.bin: bad magic");
    PromptData p;
    f.read(reinterpret_cast<char *>(&p.L), 4);
    f.read(reinterpret_cast<char *>(&p.mels), 4);
    f.read(reinterpret_cast<char *>(&p.rms), 4);
    uint32_t n = 0;
    f.read(reinterpret_cast<char *>(&n), 4);
    p.tokens.resize(n);
    f.read(reinterpret_cast<char *>(p.tokens.data()), 4 * n);
    p.features.resize(static_cast<size_t>(p.L) * p.mels);
    f.read(reinterpret_cast<char *>(p.features.data()), 4 * p.features.size());
    return p;
}

Ort::MemoryInfo g_mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

template <typename T>
Ort::Value make_tensor(const std::vector<int64_t> & shape, const std::vector<T> & data) {
    return Ort::Value::CreateTensor<T>(g_mi, const_cast<T *>(data.data()), data.size(),
                                       shape.data(), shape.size());
}

// ISTFT: re/im layout [nbins, T] (re[k*T + t]); periodic Hann window,
// window-envelope normalization, center=True two-sided crop
std::vector<float> istft(const float * re, const float * im, int nbins, int T,
                         int n_fft = 1024, int hop = 256) {
    std::vector<float> window(n_fft);
    for (int i = 0; i < n_fft; ++i) {
        window[i] = 0.5f - 0.5f * std::cos(2.f * float(M_PI) * i / n_fft);
    }
    const size_t out_len = size_t(T - 1) * hop + n_fft;
    std::vector<float> y(out_len, 0.f), env(out_len, 0.f);
    std::vector<std::complex<float>> Y(n_fft);
    std::vector<float> frame(n_fft);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < nbins; ++k) Y[k] = {re[size_t(k) * T + t], im[size_t(k) * T + t]};
        for (int k = 1; k < n_fft / 2; ++k) Y[n_fft - k] = std::conj(Y[k]);
        // iterative radix-2 inverse FFT (with 1/n normalization = irfft semantics)
        {
            auto & a = Y;
            const size_t n = a.size();
            for (size_t i = 1, j = 0; i < n; ++i) {
                size_t bit = n >> 1;
                for (; j & bit; bit >>= 1) j ^= bit;
                j ^= bit;
                if (i < j) std::swap(a[i], a[j]);
            }
            for (size_t len = 2; len <= n; len <<= 1) {
                const float ang = 2.f * float(M_PI) / float(len);
                const std::complex<float> w(std::cos(ang), std::sin(ang));
                for (size_t i = 0; i < n; i += len) {
                    std::complex<float> wn(1.f, 0.f);
                    for (size_t k = 0; k < len / 2; ++k) {
                        const std::complex<float> u = a[i + k], v = a[i + k + len / 2] * wn;
                        a[i + k] = u + v;
                        a[i + k + len / 2] = u - v;
                        wn *= w;
                    }
                }
            }
            for (auto & x : a) x /= float(n);
        }
        for (int i = 0; i < n_fft; ++i) frame[i] = Y[i].real();
        const size_t s = size_t(t) * hop;
        for (int i = 0; i < n_fft; ++i) {
            y[s + i] += frame[i] * window[i];
            env[s + i] += window[i] * window[i];
        }
    }
    const int pad = n_fft / 2;
    std::vector<float> out(out_len - 2 * size_t(pad));
    for (size_t i = 0; i < out.size(); ++i) out[i] = y[pad + i] / std::max(env[pad + i], 1e-11f);
    return out;
}

}  // namespace

struct Pipeline::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "luxtts.cpp"};
    std::shared_ptr<Ort::Session> text_enc, fm_dec, voc;
    int feat_dim = 100;
    PromptData prompt;
};

Pipeline::~Pipeline() = default;
Pipeline::Pipeline() = default;
Pipeline::Pipeline(Pipeline &&) noexcept = default;
Pipeline &Pipeline::operator=(Pipeline &&) noexcept = default;

void Pipeline::load(const std::string & models_dir, const std::string & espeak_data_dir, int threads) {
    en::phonemize_init(espeak_data_dir);
    fe_ = Frontend::load(models_dir + "/frontend");
    impl_ = std::make_unique<Impl>();
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(threads);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    impl_->text_enc = std::make_shared<Ort::Session>(impl_->env, (models_dir + "/text_encoder_prod.onnx").c_str(), opts);
    impl_->fm_dec = std::make_shared<Ort::Session>(impl_->env, (models_dir + "/fm_decoder.onnx").c_str(), opts);
    impl_->voc = std::make_shared<Ort::Session>(impl_->env, (models_dir + "/vocoder_front.onnx").c_str(), opts);
    // feat_dim cross-check (fm_decoder feature dim = mels = 100, config.json feat_dim:100)
    impl_->prompt = load_prompt(models_dir + "/prompt.bin");
    if (impl_->prompt.mels != 100) throw std::runtime_error("prompt.bin: expected 100 mel bins, got " +
                                                            std::to_string(impl_->prompt.mels) +
                                                            " — model incompatible?");
    impl_->feat_dim = 100;
}

std::vector<float> Pipeline::synthesize(const std::string & text, PipelineStats * stats) {
    auto ids = fe_.text_to_token_ids(text);
    if (ids.empty()) {
        // T_out would be 0 -> vocoder gets a zero-sized input (ORT error);
        // surface it as a clean input error instead (callers map it to 400)
        throw std::invalid_argument("text produces no synthesizable tokens (empty or unsupported content)");
    }
    std::vector<int64_t> toks(ids.begin(), ids.end());
    return synthesize_tokens(toks, stats);
}

std::vector<float> Pipeline::synthesize_tokens(const std::vector<int64_t> & token_ids,
                                               PipelineStats * stats) {
    auto & im = *impl_;
    auto t0 = std::chrono::steady_clock::now();

    // --- text encoder (text_encoder_prod: production duration formula;
    //     prompt_features_len rank [1]) ---
    std::vector<int64_t> pf_len = {im.prompt.L};
    std::vector<float> speed_v = {1.3f};  // speed 1.0 x 1.3 (generate_cpu semantics)
    std::vector<int64_t> pt(im.prompt.tokens.size());
    for (size_t i = 0; i < pt.size(); ++i) pt[i] = im.prompt.tokens[i];
    std::vector<int64_t> empty;
    std::vector<Ort::Value> te_args;
    te_args.reserve(4);
    te_args.push_back(make_tensor(std::vector<int64_t>{1, int64_t(token_ids.size())}, token_ids));
    te_args.push_back(make_tensor(std::vector<int64_t>{1, int64_t(pt.size())}, pt));
    te_args.push_back(make_tensor(std::vector<int64_t>{1}, pf_len));
    te_args.push_back(make_tensor(empty, speed_v));
    const char * te_in[] = {"tokens", "prompt_tokens", "prompt_features_len", "speed"};
    const char * te_out[] = {"text_condition"};
    auto text_out = im.text_enc->Run(Ort::RunOptions{nullptr}, te_in, te_args.data(), 4, te_out, 1);
    auto tshape = text_out[0].GetTensorTypeAndShapeInfo().GetShape();
    const int64_t T_cond = tshape[1], cond_dim = tshape[2];
    const float * tcp = text_out[0].GetTensorMutableData<float>();
    std::vector<float> text_condition(tcp, tcp + size_t(T_cond) * cond_dim);

    // --- sampling setup ---
    const int feat_dim = im.feat_dim;
    std::mt19937 rng(42);  // production runs unseeded (independent random take per
                           // request); CLI/server default 42 for reproducibility —
                           // distribution equivalence is the goal, not bit-exactness
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(size_t(T_cond) * feat_dim);
    for (auto & v : x) v = nd(rng);
    std::vector<float> speech(size_t(T_cond) * im.prompt.mels, 0.f);
    const int64_t copy_rows = std::min<int64_t>(T_cond, im.prompt.L);
    for (int64_t r = 0; r < copy_rows; ++r)
        std::memcpy(&speech[size_t(r) * im.prompt.mels], &im.prompt.features[size_t(r) * im.prompt.mels],
                    im.prompt.mels * sizeof(float));
    const int num_step = 4;
    const float t_shift = 0.9f, guidance = 3.0f;
    std::vector<float> ts(num_step + 1);
    for (int i = 0; i <= num_step; ++i) {
        const float t = float(i) / num_step;
        ts[i] = t_shift * t / (1.f + (t_shift - 1.f) * t);
    }
    std::vector<float> guidance_v = {guidance};

    // --- anchor-based sampling loop ---
    const char * fm_in[] = {"t", "x", "text_condition", "speech_condition", "guidance_scale"};
    const char * fm_out[] = {"v"};
    const std::vector<int64_t> shape_x{1, T_cond, feat_dim};
    const std::vector<int64_t> shape_tc{1, T_cond, cond_dim};
    const std::vector<int64_t> shape_sc{1, T_cond, im.prompt.mels};
    std::vector<float> v_buf(x.size()), x1p(x.size()), x0p(x.size());
    for (int step = 0; step < num_step; ++step) {
        const float t_cur = ts[step], t_next = ts[step + 1];
        std::vector<float> t_cur_v = {t_cur};
        std::vector<Ort::Value> fm_args;
        fm_args.reserve(5);
        fm_args.push_back(make_tensor(empty, t_cur_v));
        fm_args.push_back(make_tensor(shape_x, x));
        fm_args.push_back(make_tensor(shape_tc, text_condition));
        fm_args.push_back(make_tensor(shape_sc, speech));
        fm_args.push_back(make_tensor(empty, guidance_v));
        auto out = im.fm_dec->Run(Ort::RunOptions{nullptr}, fm_in, fm_args.data(), 5, fm_out, 1);
        std::memcpy(v_buf.data(), out[0].GetTensorMutableData<float>(), v_buf.size() * sizeof(float));
        for (size_t i = 0; i < x.size(); ++i) {
            x1p[i] = x[i] + (1.f - t_cur) * v_buf[i];
            x0p[i] = x[i] - t_cur * v_buf[i];
        }
        if (step < num_step - 1) {
            for (size_t i = 0; i < x.size(); ++i) x[i] = (1.f - t_next) * x0p[i] + t_next * x1p[i];
        } else {
            x.swap(x1p);
        }
    }

    // --- crop prompt region -> permute -> /0.1 ---
    const int64_t T_out = T_cond - im.prompt.L;
    std::vector<float> mel(size_t(im.prompt.mels) * size_t(T_out));
    for (int64_t t = 0; t < T_out; ++t)
        for (int f = 0; f < im.prompt.mels; ++f)
            mel[size_t(f) * T_out + size_t(t)] = x[(size_t(im.prompt.L) + size_t(t)) * feat_dim + f] / 0.1f;

    // --- vocoder ---
    Ort::Value v_mel = make_tensor(std::vector<int64_t>{1, im.prompt.mels, T_out}, mel);
    const char * voc_in[] = {"mel"};
    const char * voc_out[] = {"re", "im"};
    auto vocres = im.voc->Run(Ort::RunOptions{nullptr}, voc_in, &v_mel, 1, voc_out, 2);
    const float * re = vocres[0].GetTensorMutableData<float>();
    const float * imr = vocres[1].GetTensorMutableData<float>();
    auto pcm = istft(re, imr, 1024 / 2 + 1, int(T_out));

    // --- clamp + volume matching (generate_cpu semantics) ---
    for (auto & s : pcm) s = std::max(-1.f, std::min(1.f, s));
    if (im.prompt.rms < 0.1f) {
        const float scale = im.prompt.rms / 0.1f;
        for (auto & s : pcm) s *= scale;
    }

    if (stats) {
        stats->T_cond = T_cond;
        stats->T_out = T_out;
        stats->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    return pcm;
}

}  // namespace luxtts