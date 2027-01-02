# luxtts.cpp

**[English](README.md) | 简体中文**

[LuxTTS](https://huggingface.co/YatharthS/LuxTTS) 文本转语音的 C++ 重实现 —— **运行时零 Python/PyTorch 依赖**。

[![CI](https://github.com/zenoda/luxtts.cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/zenoda/luxtts.cpp/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

[LuxTTS](https://github.com/ysharma3501/LuxTTS) 是基于 ZipVoice 的轻量 TTS（4 步蒸馏流匹配 + Vocos 声码器，Apache 2.0）。`luxtts.cpp` 用 ONNX Runtime 把完整生产流水线移植到原生 C++：同音色、同语义，运行时无 Python。

## 演示

CPU 合成，零样本参考音色，24 kHz 单声道。点击即可播放/下载：

| 语言 | 样例 | 文本 |
|---|---|---|
| 中文 | [demo/zh.wav](demo/zh.wav) | 现在是2027年1月1日中午12点30分，欢迎使用纯C++实现的文本转语音引擎。 |
| English | [demo/en.wav](demo/en.wav) | Hello, this is a text to speech engine running on a plain CPU. It needs no Python at all. |

## 特性

- 零样本音色克隆：几秒钟参考音频（+ 固定转写）即可克隆音色
- 中英文支持（英文走 espeak-ng 前端）
- 24 kHz 单声道输出；HTTP 服务与 LuxTTS 官方 Python 服务线路兼容（可直接替换）
- 纯 CPU —— 无需 GPU（16 线程服务器 CPU RTF ≈ 0.3；老旧笔记本 ≈ 2–3，离线/批量场景足够）
- 与参考实现逐项验证：前端 token parity、归一化 fuzz parity、与 torch 流水线同 seed 波形相关 1.0、ASR 回环逐字正确

## 工作原理

```
文本
  → 前端：cn2an 数字规范化、词典分词 + 变调、pypinyin 音节→声母/韵母 token；
    英文：EnglishTextNormalizer + espeak-ng
  → text_encoder_prod.onnx：生产时长公式 + 逐帧 token 嵌入 gather
  → 锚点式流匹配采样器（4 步，CFG guidance 嵌入 fm_decoder 内部）
  → vocoder_front.onnx（24 kHz 直出路径）+ C++ ISTFT
  → HTTP：GET /tts_stream · POST /tts · GET /healthz
```

完整设计决策与验证记录见 [docs/ARCHITECTURE.zh-CN.md](docs/ARCHITECTURE.zh-CN.md)。

## 快速开始

环境要求：Linux x86-64、CMake ≥ 3.20、C++20 编译器（GCC ≥ 11 / clang ≥ 16）、curl/git。模型导出另需 Python 3 + torch（仅构建期）。

```sh
# 1. 第三方构建依赖：
#    ONNX Runtime 1.32.0（官方 release）+ piper-phonemize v1.5.9（源码构建）+ espeak-ng 数据
./scripts/fetch_third_party.sh

# 2. 构建
cmake -S src -B src/build -DCMAKE_BUILD_TYPE=Release
cmake --build src/build -j
# -> src/build/luxtts-cli、src/build/luxtts-server
```

### 模型资产（仅构建期）

运行时资产位于 `models/`（不入库）。**快速通道——预打包资产**：直接下载打包好的运行时文件（无需 Python/torch）：

```sh
modelscope download --model zenoda/luxtts.cpp-models --local-dir models
```

——然后直接进入[运行](#运行)一节。也可以自行生成（更换 LuxTTS 版本、检查流水线、定制词典/音色）：用下面的 export 脚本——此步骤需要 Python + torch；运行时是纯 C++：

```sh
pip install -r export/requirements.txt
git clone https://github.com/ysharma3501/LuxTTS          # 参考代码（zipvoice 包）
hf download YatharthS/LuxTTS --local-dir models/luxtts   # 检查点（~1 GB）
# 中国大陆镜像：
#   modelscope download --model hf/YatharthS-LuxTTS --local-dir models/luxtts

# 前端词典 + 黄金语料 -> models/frontend/
python3 export/convert_dicts.py

# 你的参考音频（3–10 秒，干净人声）及其准确转写：
REF=你的参考音频.wav; TXT="参考音频的准确转写文本"

python3 export/export_prod.py    --ref-wav $REF --ref-text "$TXT"  # text_encoder_prod.onnx（并复制 fm_decoder.onnx）
python3 export/vocoder_export.py --ref-wav $REF                    # vocoder_front.onnx（自带 parity 校验）
python3 export/encode_prompt.py  --ref-wav $REF --ref-text "$TXT"  # prompt.bin —— 被克隆的音色
```

`models/` 最终内容（~0.5 GB，全部由运行时消费）：

| 文件 | 大小 | 用途 | 来源 |
|---|---|---|---|
| `text_encoder_prod.onnx` | ~17 MB | 文本编码器（生产时长公式） | `export/export_prod.py` |
| `fm_decoder.onnx` | ~455 MB | 流匹配解码器（4 步锚点采样） | 从 LuxTTS 检查点复制 |
| `vocoder_front.onnx` | ~52 MB | 声码器前端：mel → 幅度/相位（自包含） | `export/vocoder_export.py` |
| `prompt.bin` | ~0.2 MB | 固化的参考音色编码 | `export/encode_prompt.py` |
| `frontend/phrases.tsv` | ~1.2 MB | 短语 → 逐字读音（47k 条） | `export/convert_dicts.py` |
| `frontend/singles.tsv` | ~0.4 MB | 单字 → 读音（44k 条） | `export/convert_dicts.py` |
| `frontend/syllables.tsv` | ~17 KB | TONE3 音节 → 声母/韵母 token 拆分（预计算） | `export/convert_dicts.py` |
| `frontend/tokens.txt` | ~3 KB | token 词表（~360 项） | 检查点复制 |
| `frontend/jieba_words.txt` | ~3.4 MB | 分词词表（349k 条） | `export/convert_dicts.py` |

`export/convert_dicts.py` 还会产出 `frontend/corpus.jsonl` —— 测试黄金语料（仅 `tests/parity_harness.py` 使用），运行时不加载。英文前端的 espeak-ng 数据**不在** `models/` 下——经 `ESPEAK_DATA` / `--espeak-data` 配置。

`--luxtts-src`（LuxTTS 克隆，默认 `../LuxTTS`）与 `--model-dir`（检查点，默认 `models/luxtts`）可按脚本覆盖，也可用环境变量 `LUXTTS_SRC` / `LUXTTS_MODEL_DIR`。音色本身见[音色克隆](#音色克隆)一节。

### 运行

```sh
# CLI（输出 float32 WAV + RTF 统计）
./src/build/luxtts-cli --models models --text "你好，世界。" --out hello.wav

# HTTP 服务（在仓库根目录运行，或显式设置 MODELS_DIR/ESPEAK_DATA）
./src/build/luxtts-server
```

## 音色克隆

音色即参考音频的音色——LuxTTS 是零样本的：无需训练、无需微调，几秒参考音频即可。

`prompt.bin` 是参考音频的固化离线编码（mel 特征 + prompt token + 响度）；纯 C++ 运行时只读取它，全部编码发生在 `export/encode_prompt.py`（构建期 Python）。

```sh
# 1. 参考音频：3–10 秒干净、风格一致的语音 + 它的准确转写文本
# 2. 编码（数秒，仅 CPU；取参考音频的前 5 秒）
python3 export/encode_prompt.py --ref-wav voice.wav --ref-text "voice.wav 的准确转写" --rms 0.3

# 3. CLI 与 server 立即以该音色合成
./src/build/luxtts-cli --models models --text "任意文本" --out out.wav
```

**更换音色**：用不同的 `--ref-wav` / `--ref-text` 重新编码即可——无需重新导出模型、无需重编译、无需 GPU。

注意：

- 转写必须与音频严格一致；错位会降低克隆音色质量。
- 参考音频的风格、音域、响度会被带过来：安静的录音产出偏轻的语音——调高 `--rms`（0.2–0.4）补偿；默认 `0.01` 在安静参考上会得到偏弱且音量塌陷的语音（详见 [docs/ARCHITECTURE.zh-CN.md](docs/ARCHITECTURE.zh-CN.md)）。
- 一个部署一个音色：HTTP 协议没有按请求的音色参数（官方服务同样如此）；换音色 = 重新编码 + 重启服务。

## 错音修正

读音来自转储的前端词典（基于 pypinyin）。某个词读错——多音字最常见——时，加修正并重新生成：

1. 在 `export/polophone_fixes.json` 添加词（或单字），逐字一个读音：

```json
{
  "查查": [["chá"], ["cha"]],
  "嚼": [["jiáo"]],
  "东西": [["dōng"], ["xi"]]
}
```

   带声调符号（ā á ǎ à…）= 显式声调 1–4；不带声调（如 `xi`）= 轻声（5）。

2. 重新生成词典——此步必须，运行时只读转储后的文件：

```sh
python3 export/convert_dicts.py
```

3. 无需重编译：重启 server（CLI 自动生效）。验证：

```sh
./src/build/luxtts-cli --models models --dump-tokens "查查"
```

文件里已带生产的 查查 修正——pypinyin 默认词典会误读为 zhāzhā。

## HTTP API

| 端点 | 响应 |
|---|---|
| `GET /tts_stream?text=...` | int16 PCM，24 kHz 单声道（`audio/x-pcm`） |
| `POST /tts` `{"text": "..."}` | WAV（1ch/16bit/24kHz） |
| `GET /healthz` | `{"ok":true,...}` |

环境变量：`PORT`（默认 9014）、`MODELS_DIR`（默认 `models`）、`ESPEAK_DATA`（默认 `third_party/piper-phonemize/espeak-ng-data`）、`THREADS`（默认 16）。协议与官方 `luxtts_server.py` 一致，现有客户端零改动替换。合成串行化（对话场景天然串行）。服务无鉴权/TLS —— 请部署在可信网络或反向代理之后。

systemd unit 模板见 [luxtts.cpp.service](luxtts.cpp.service)（改好路径后 `systemctl enable --now`）。`cmake --install <prefix>` 生成 `bin/` + `lib/` 自包含布局（`$ORIGIN/../lib` RPATH）。

## 验证

- 前端 token parity（对照 Python 参考前端）：语料 **18/20** 逐 token 精确（2 处已知 jieba-HMM 分词分歧，已记录在案）
- 中文数字规范化（cn2an）parity：**15/15** 精确
- 英文归一化 fuzz：**342/342** 精确（对照基于 `inflect` 的参考实现）
- 图链路 vs torch 参考（同 seed）：波形 **corr = 1.00000000**，长度精确一致（生产时长公式）
- 声码器导出 parity：max|diff| = 5.8e-06（float32 舍入级）
- ASR 回环：生产语句逐字正确；跨平台波形等价

parity 测试可自己跑：[tests/](tests/)（CI 每次推送都会运行其中两个免模型的严格检查）。

## 目录结构

```
src/        C++ 运行时：前端、流水线、CLI、HTTP 服务（CMake）
export/     构建期 Python：词典转储、ONNX 导出、prompt 编码
tests/      parity 测试（前端 token、cn2an、英文归一化）
scripts/    third_party 获取脚本（ONNX Runtime、piper-phonemize、espeak-ng 数据）
docs/       ARCHITECTURE（+ 简体中文）—— 设计与验证记录
demo/       样例音频
models/     运行时资产（生成物，不入库 —— 见快速开始）
third_party/ 构建依赖（脚本获取，不入库）
```

## 相关工作

[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 原生支持 ZipVoice（LuxTTS 所属家族），并有官方 int8 蒸馏模型。我们做过 A/B 实测：其标准 Euler 采样 + 前端组合会产生可闻瑕疵（高频噪声突发、词典词条错误的多音字读错），而 LuxTTS 流水线干净 —— 见 [docs/ARCHITECTURE.zh-CN.md](docs/ARCHITECTURE.zh-CN.md#相关工作)。这正是本项目选择完整原生移植、而非集成 sherpa-onnx 的原因。

## 许可证

- 本代码：**Apache 2.0**（见 [LICENSE](LICENSE)）。
- 运行时二进制链接 [piper-phonemize](https://github.com/csukuangfj/piper-phonemize)（**GPL-3.0**，内部静态打包 [espeak-ng](https://github.com/espeak-ng/espeak-ng)，GPL-3.0）。分发该二进制即对被链接组件承担 GPL 义务；仅源码构建自用不受影响。
- 模型资产：LuxTTS / ZipVoice 为 **Apache 2.0**。
- 前端词典数据派生自 pypinyin / jieba / cn2an / inflect —— 各自许可见其项目。