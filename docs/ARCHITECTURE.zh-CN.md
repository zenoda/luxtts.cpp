# 架构设计

本文档说明 `luxtts.cpp` 的工作原理、每个部件的形态缘由，以及背后的验证记录。
（项目早期的内部调研日志先于本文档存在；其结论已提炼于此。）

## 总览

目标：原生运行 LuxTTS 完整生产流水线 —— 运行时零 Python/PyTorch 依赖 ——
且服务协议与参考 `luxtts_server.py` 线路兼容（可直接替换）。

```
文本
  → 前端：cn2an 数字规范化、词典分词 + 变调、pypinyin 音节 → 声母/韵母 token；
    英文：EnglishTextNormalizer + espeak-ng 音素
  → text_encoder_prod.onnx：生产时长公式 + 逐帧 token 嵌入 gather   [1, L, 100]
  → 锚点式流匹配采样器 × 4 步（fm_decoder.onnx，CFG guidance 嵌入图内部）
  → 裁剪 prompt 段 → permute → ×10
  → vocoder_front.onnx：mel → (re, im)   [1, 1026, T']
  → C++ ISTFT（周期 Hann，n_fft=1024，hop=256，center）→ 24 kHz PCM
  → clamp(-1, 1) + 音量匹配（prompt rms）
```

参考实现：[ysharma3501/LuxTTS](https://github.com/ysharma3501/LuxTTS)
（`zipvoice/onnx_modeling.py` —— `sample` / `generate_cpu`）。下述每个部件
都是对照该参考移植并做 parity 验证的。

## 运行时部件

### 1. 前端（`src/frontend.cpp`、`src/english.cpp`）

中文路径，对照 Python `EmiliaTokenizer`：

1. `map_punctuations` 标点替换表；
2. 切段分类（`get_segment`）：zh（U+4E00–9FA5）/ en（ASCII 字母）/ `<>`拼音 /
   `[]`标签 / other，段合并；
3. `cn2an.transform(text, "an2cn")` 移植 —— 六个有序 pass：区间
   （3-5元 → 三到五元）、日期（年逐字读、月日数值读）、分数（3/4 → 四分之三）、
   百分比、摄氏（℃ → 摄氏度）、裸数字；全角 → 半角预处理；
4. 分词：转储词典上的 max-match（pypinyin 短语键 47k ∪ jieba 词 349k）；
5. 读音：短语词典 → 逐字单字词典；随后段内变调（`_third_tone` 连续三声规则、
   `_bu` 不、`_yi` 一）；
6. `separate_pinyin` 拆分：声母+`0` / 带调韵母；非法 TONE3 原样透传；
7. `tokens.txt` 映射，OOV token 跳过（与 Python 一致）。

英文路径：`EnglishTextNormalizer.normalize` 全移植（20 缩写整词展开 +
有序数字规则，含 1000 < n < 3000 年份特例与 `inflect` group=2/zero="oh"
行为），再经 piper-phonemize 走 espeak-ng 音素（与 Python 黄金输出同源代码库）。

词典为构建期转储（`export/convert_dicts.py`），含 `POLYPHONE_FIXES`
（`export/polophone_fixes.json`）：pypinyin 默认词典把 查查 误读为
zhāzhā；生产系统做了覆盖修正，转储词典复刻生产行为（查查 → cha2 cha2）。

### 2. text_encoder_prod.onnx（`export/export_prod.py`）

官方自带 `text_encoder.onnx` 的时长公式不同：

| | 公式 | 长句 |
|---|---|---|
| 官方包装器 | `ceil(pl/ptl × (ptl+tl)/speed)` | 822 帧 |
| 生产（`ratio_duration`） | `pl + ceil(pl/ptl × tl/speed)` | 897 帧 |

差异影响长度与韵律，因此按生产公式重新导出（结构其余与官方
`OnnxTextModel` 一致，另加 `features_len` 标量输出）。官方包装器其余语义
已验证与生产一致：text_condition 构造（重复 gather ≡ 生产 gather）、
padding_mask 语义。

### 3. 锚点式流匹配采样器（`src/pipeline.cpp`）

4 步，时间步 `t' = t_shift·t / (1 + (t_shift−1)·t)`，t_shift=0.9，
guidance_scale=3.0（作为嵌入在 fm_decoder 图内部消费），speed=1.3。
每步以网络速度 `v` 计算：

```
x1_pred = x + (1 − t)·v          # 干净端点预测
x0_pred = x − t·v                # 噪声起点预测
x ← (1 − t_next)·x0_pred + t_next·x1_pred    （锚点插值）
末步：x ← x1_pred                # 吸附到干净预测
```

这*不是*标准 Euler 步 —— 锚点插值正是 LuxTTS/ZipVoice 蒸馏采样器的做法，
且至关重要：见「相关工作」的 A/B 实证（同权重下标准 Euler 产生可闻瑕疵）。

### 4. 声码器：24 kHz 直出路径（`export/vocoder_export.py`）

`vocoder_front.onnx` = Vocos backbone + `head.out` Linear(512→1026) +
幅度/相位分解（`exp`/`clip`/`cos`/`sin` → re/im）。ISTFT 留在 C++
（周期 Hann，n_fft=1024，hop=256，win=1024，center 裁剪，窗包络归一 ——
与 `torch.istft` 等价；已对 numpy/torch 验证到 float32 舍入级）。

生产模型另带 48 kHz 机器（linacodec 上采样器 + head_48k），其输出再重采样
回 24 kHz。它在 24 kHz 交付点上没有可闻贡献：原生 24k vs 生产
merged-48k→24k 实测 corr = 0.999861（>12 kHz 反正正是重采样抗混叠滤波
丢弃的内容）。因此 C++ 路径只用直出 24k head。

### 5. 固化 prompt（`export/encode_prompt.py` → `models/prompt.bin`）

参考音频编码（mel 特征 ×0.1、rms、prompt tokens、长度）在构建期一次计算
并固化为 `prompt.bin`。运行时不做 mel 提取、不需要 Whisper/转写器。克隆的
音色即你编码的 `--ref-wav`/`--ref-text`；音量匹配在 `prompt_rms < 0.1` 时
按 `prompt_rms/0.1` 缩放输出（generate_cpu 语义）。

**条件强度（`--rms`）是响度旋钮。** `rms_norm` 只增强安静音频（绝不衰减），
因此安静的参考录音配默认 `--rms 0.01` 得不到增强：prompt 特征偏弱，模型输出
可能音量小且不均匀——中段塌到近静音。调高 `--rms`（0.2–0.4）可放大 prompt
特征，得到更响、更均匀的语音。固化的 `prompt_rms`（原始录音 rms）独立驱动
音量匹配缩放，与 `--rms` 无关。

### 6. HTTP 服务（`src/server.cpp`）

与参考 Python 服务协议兼容：`GET /tts_stream`（int16 PCM 24 kHz）、
`POST /tts`（WAV）、`GET /healthz`。极简无依赖 HTTP/1.1，合成串行化
（对话场景天然串行）。无鉴权/TLS —— 可信网络部署。

## 语义说明

- **Seed**：生产 LuxTTS 不带 seed —— 每次请求都是独立随机 take（用户接受
  同文本的不同演绎）。C++ CLI/服务默认 seed 42 供复现。目标是*分布等价*
  而非位精确：C++ 与生产的波形跨 take 相关 ≈ 0 属预期、非 bug；长度精确一致。
- **平台无关性**：ORT 运行时调度 CPU 特性；已验证服务器级 CPU 与无 AVX2
  老旧笔记本之间波形等价（同 seed corr = 1.000000）。

## 验证记录

| 检查 | 参考 | 结果 |
|---|---|---|
| 前端 token parity | Python 前端黄金语料（20 句，`corpus.jsonl`） | **18/20** 精确（2 处已知分歧见下） |
| cn2an parity | `cn2an.transform(an2cn)` | **15/15** 精确 |
| 英文归一化 fuzz | `EnglishTextNormalizer`（基于 inflect） | **342/342** 精确（1900–2100 年份、随机整数、混排） |
| 图链路 vs torch | 同 seed 42、生产公式 | **corr = 1.00000000**，max\|diff\| ~2e-4（vocos 路径），长度与生产精确一致（6.08 s / 1.83 s） |
| 声码器导出 | torch head+ISTFT 全路径 | max\|diff\| = **5.8e-06**（float32 舍入级） |
| ASR 回环 | 生产语句 | 逐字正确（含 3点15分 —— sherpa-onnx 读错的案例） |
| 跨平台 | 同 seed、两代 CPU | corr = **1.000000** |

### 已知前端分歧（2/20）

均为 jieba-HMM 分词怪癖，词典 max-match 不可复现；声学影响 = 罕见语境一声调差：

1. 他一个人一本书 —— jieba HMM 造出 人一 段（段末得 yi1）；C++ 路径切
   人|一本（yi4）。
2. $128.5 —— jieba 把 点五 留在同段（三连 dian2）；C++ 路径拆开（dian3）。

## 已知局限

- 上述 2 处前端分歧。
- 设计为纯 CPU。16 线程服务器 CPU RTF ≈ 0.3；老旧双核笔记本 ≈ 2–3
  （离线/批量场景，非实时）。
- HTTP 服务刻意极简：无鉴权/TLS、无分块流式（整体 Content-Length；客户端
  自行分块播放）、合成串行化。
- fm_decoder 以 B=1 运行且无 padding_mask 输入 —— 已验证批大小 1 时与
  生产 mask 行为等价。

## 相关工作

[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 原生支持 ZipVoice
（LuxTTS 所属模型家族），有官方 int8 蒸馏模型与 24 kHz Vocos ONNX。它曾作为
最低成本路线（「sherpa 原样」选项）被评估，并与原生流水线 A/B 实测：

- **能跑**：生产参考音频零样本克隆成功；CPU RTF 0.5–0.9（int8）。
- **前端缺口**：无中文数字规范化（阿拉伯数字被静默丢弃 —— 调用方预规范化
  可修复）；查查 词条数据错误（zh0 a1 = zhāzhā → 扎扎；lexicon 覆盖可修复）。
- **音质门槛未过**：sherpa 流水线输出存在一致瑕疵 —— 静音间隙后高频噪声
  突发（5–8 kHz，rms 高达 0.14，LuxTTS 流水线同区域仅呼吸声级 ≤ 0.007）；
  ASR 把 3点15分 误听为 3点时五分。用户试听判定：「有点差」。
- **决定性对照实验**：*同一套* fp32 ONNX 权重（与 sherpa int8 模型 I/O
  签名、词表完全一致 —— 同宗实锤）走 *LuxTTS* 流水线（锚点采样器 +
  pypinyin/jieba 前端 + torch 声码器）→ 输出完美，RTF 0.32。权重无罪；
  sherpa 流水线（主嫌标准 Euler 采样器，前端/声码器亦有嫌疑）是病灶。

这正是本项目做完整原生移植、而非集成 sherpa-onnx 的原因。

## 模型资产

| 文件 | 生成方式 |
|---|---|
| `text_encoder_prod.onnx` | `export/export_prod.py`（生产公式重导出） |
| `fm_decoder.onnx` | 从 LuxTTS 检查点复制（HF `YatharthS/LuxTTS` 自带） |
| `vocoder_front.onnx` | `export/vocoder_export.py`（源自 `vocoder/vocos.bin`） |
| `prompt.bin` | `export/encode_prompt.py`（你的参考音频 + 转写） |
| `frontend/` | `export/convert_dicts.py`（词典 + 黄金语料） |

## 致谢与归属

- [LuxTTS](https://github.com/ysharma3501/LuxTTS) / [ZipVoice](https://github.com/k2-fsa/ZipVoice) —— 模型与参考实现，Apache 2.0
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) —— MIT
- [piper-phonemize](https://github.com/csukuangfj/piper-phonemize) / [espeak-ng](https://github.com/espeak-ng/espeak-ng) —— GPL-3.0（英文前端音素化）
- pypinyin / jieba / cn2an / inflect —— 前端参考行为与词典数据；许可见各自项目