# luxtts.cpp：LuxTTS 去 Python 依赖

立项 2027-01-01。目标：LuxTTS 以纯原生运行时运行，去掉 Python/PyTorch 运行依赖；协议与现有 luxtts_server.py 兼容（GET /tts_stream int16 PCM 24kHz、POST /tts WAV、GET /healthz），网关零改动。生产已切换原生运行时（.71 纯 CPU，2027-01-01）；X230 CPU 离线定位。

**2027-01-01 第二轮调研修订**：发现成熟已有成果（sherpa-onnx 原生支持 ZipVoice），策略从「自研 C++ 全家桶」改为「吸收已有成果 + 实证验证」，见下。

## 现状调研（.71）

### 生产链路

.71 :9013 `luxtts.service`，代码 server/luxtts_server.py（仓库版本化 + 部署 ~/mate-services/）。
ZipVoice 4 步蒸馏 + 48kHz Vocos + linacodec 上采样，fp32，显存 ~842MB（与 strata 共卡 GPU1），RTF≈0.11。
固定音色：encode_prompt(zero_shot_prompt.wav, duration=5, rms=0.01) 启动预编码；PROMPT_TRANSCRIPT 固定转写。
采样参数：num_steps=4、t_shift=0.9、guidance_scale=3.0、speed=1.0、return_48k=True → 48k 生成 → 重采样 24k。
多音字纠正：POLYPHONE_FIXES（pypinyin 短语词典覆盖，如 查查→cha2 cha2）。

### 模型与代码

- 代码 ~/LuxTTS = **ysharma3501/LuxTTS**（LuxTTS 作者基于小米 ZipVoice 的衍生，Apache 2.0）：
  - luxvoice.py：LuxTTS 类（encode_prompt + generate_speech；GPU 走 modeling_utils.generate，CPU 走 onnx_modeling.generate_cpu）；
  - modeling_utils.py / onnx_modeling.py：torch 与 ONNX 两条推理路径（generate_cpu = C++ parity 参考）；
  - bin/：onnx_export.py / infer_zipvoice_onnx.py / tensorrt_export.py（官方脚本）；
  - 前端：tokenizer.py（jieba + pypinyin + espeak 可选）、normalizer.py（cn2an 数字 + inflect）。
- 模型 ~/luxtts-models（ModelScope 镜像 hf/YatharthS/LuxTTS，apache-2.0）：
  - fm_decoder.onnx 477MB + int8 版 124MB、text_encoder.onnx 17.6MB + int8 版 5.6MB（**已 ONNX**）；
  - model.pt 491MB、tokens.txt、vocoder/vocos.bin 64MB（**唯一纯 torch 组件**：MelSpectrogram 24k → VocosBackbone dim=512×8 → ISTFTHead 24k + head_48k + linacodec UpSamplerBlock[2,1]）。
- LuxTTS 自述（模型 README）：① Based on ZipVoice, distilled to 4 steps（fm 与 sherpa 的 zipvoice-distill 同宗）；② 48kHz 声码器（与 24k 的差异点）；③ 非标准 Euler 的高质量采样器。

## 已有成果吸收（第二轮调研，2027-01-01）

### sherpa-onnx（k2-fsa）原生支持 ZipVoice —— 项目基石

- **全语言绑定**：C/C++、Python、**Go**（官方 Go API 示例，CHANGELOG #3334）、Rust、JS/WASM、Kotlin/Java、C#、Swift、Dart——mate 网关是 Go，绑定现成；
- **流式回调**（#3332）：生成中逐块出音频，对上网关流式消费；
- **零样本克隆接口**：referenceAudio + referenceSampleRate + referenceText + numSteps（=4）——与生产 LuxTTS 同机制（同参考音频即可克隆同音色）；
- **原始音素输入**（v2.0.0+，issue #2675）：多音字纠正可走音素注入/lexicon 覆盖，比 pypinyin 词典补丁干净；
- **官方模型发布**：`sherpa-onnx-zipvoice-distill-int8-zh-en-emilia`（encoder/decoder int8 + espeak-ng-data + lexicon + tokens）+ `vocos_24khz.onnx`（**声码器官方已 ONNX 化**）；
- 前端：espeak-ng + lexicon（与生产 pypinyin+jieba+cn2an 前端不同——多音字行为需 A/B 验证）。

### ISTFT/声码器导出的现成方案（备选路线用）

- k2-fsa 生态自带 C++ ISTFT（sherpa 内部 `knf.IStft`）；
- mush42/istft-onnx（纯 ONNX ISTFT 图）；DakeQQ/STFT-ISTFT-ONNX（Conv1d/ConvTranspose1d 替换 FFT，任意 ORT 后端可跑）；
- audiojs/neural-vocode：backbone→(re,im) 导出 + ISTFT 外置，带 <1e-4 保真验证脚本（可抄的范式）；
- gemelo-ai/vocos 完整导出脚本；phoonnx 的 numpy overlap-add ISTFT 参考实现（center/pad 处理细节可抄）。

## 策略（三选项，实证验证定夺）

| 选项 | 内容 | 成本 | 风险 |
|---|---|---|---|
| **1. sherpa 原样** | sherpa-onnx + 官方 int8 distill 模型 + vocos_24khz.onnx，生产参考音频克隆 | 最低（零导出） | int8 质量降、24k vs 48k、标准 Euler 采样器、前端差异 |
| **2. sherpa + 我们的模型** | sherpa 运行时 + 本地 fp32 ONNX（I/O 兼容性需验证）+ 自导出 48k 声码器（现成范式） | 中 | ONNX 接口/tokens 兼容性、声码器导出保真 |
| **3. 自研 C++** | 原 M2-M3 计划（ORT + 采样循环 + 前端移植） | 高 | 仅当 1/2 全失败时回退 |

**质量门槛始终是用户耳朵**：生产 LuxTTS（48k 路径）是满意基准，任何选项先 A/B 试听再谈集成。

## 里程碑（修订）

- **M0 调研** ✅（两轮：栈结构 + 已有成果）
- **M1 实证验证** ✅（2027-01-01，sherpa-onnx 2.0.4 + 官方 int8 distill 模型 + vocos_24khz.onnx，.71 CPU 8 线程）：
  - **跑通**：生产参考音频（zero_shot_prompt.wav）零样本克隆合成成功，RTF 0.5~0.9（int8 CPU，44 线程预计更低），24kHz 输出，流式回调 API 可用（generate 带 callback 参数）。
  - **问题 1：数字被吞**——sherpa 前端不做中文数字规范化，阿拉伯数字静默丢弃（「2026年12月31日」→「年月日」）。**解法已验证**：调用方预规范化（数字→汉字）后合成，回环全对（「二零二六年十二月三十一日…一百二十八点五元」→ 转写 2026/12/31/128.5 元）。转换是简单规则逻辑，易移植 Go/C++。
  - **问题 2：查查→扎扎**——根因查实：**lexicon.txt 数据错误**（「查查 zh0 a1 zh0 a1」即 zhāzhā，与 LuxTTS pypinyin 词典错误同性质）；词条语境（检查/调查）sherpa 读对，仅词典错条目翻车。**解法已验证**：lexicon 改「查查 ch0 a2 ch0 a2」后回环全对。纠正走数据层（lexicon 覆盖层，同生产 POLYPHONE_FIXES 机制）。
  - **音质门槛未过（用户耳朵判定「有点差」）**→ 触发变量分离诊断（M1.5）。
- **M1.5 变量分离诊断** ✅（2027-01-01，决定性实验）：
  - sherpa 系输出在「下午三点十五分」处有怪声（用户指出，全部 sherpa 输出一一致）；ASR 回环一律「3点时五分」；频谱分析：sherpa 输出反复「静音间隙→高频噪声爆发」（重心 5-8kHz、rms 高达 0.14），LuxTTS 生产同区域仅呼吸声级别（rms ≤0.007）。
  - **对照实验**：同 fp32 ONNX 权重（与 sherpa int8 模型 I/O 签名完全一致、tokens.txt 词表一致——同宗实锤）+ **LuxTTS 自己的流水线**（onnx_modeling.generate_cpu：LuxTTS 采样器 + pypinyin/jieba 前端 + torch vocos 48k→24k）→ 回环完美（「3点15分」读对）、频谱仅呼吸声级别、**RTF 0.32（.71 CPU 16 线程，无 GPU 即实时）**。试听素材 luxcpu_same.wav。
  - **结论**：怪声源于 **sherpa 流水线**——主嫌是标准 Euler 采样器（LuxTTS sample() 是「锚点式采样」：每步 v→x₁_pred=x+(1-t)v、x₀_pred=x-tv，锚定插值 x=(1-t_next)x₀_pred+t_next·x₁_pred，末步吸附 x₁_pred，与标准 Euler 本质不同）；sherpa 前端/声码器亦有嫌疑。**模型权重无罪**。
  - **路线定夺 → 选项 3**：原生移植 LuxTTS 完整流水线（generate_cpu 为参考实现，已验证 1.7s/5.28s）。组成：① 模型=现有 fp32 ONNX 直用（ORT，I/O 已验证）；② 采样器=30 行锚点式编排移植 C++（易）；③ 前端=cn2an 数字规则 + jieba 分词 + pypinyin 词典 + EmiliaTokenizer + POLYPHONE_FIXES 移植（**工作量最大项**，词典离线转 C++ 数据，逐 token 对照验收）；④ 声码器=vocos.bin 48k 路径导出（backbone→re/im + ISTFT C++（mush42/knf 范式）+ linacodec upsampler + freq_range=12000）；⑤ prompt 编码=离线固化文件（process_audio 的 mel+rms+duration 预计算）；⑥ 运行时拉取消除（load_models_cpu 硬编码 snapshot_download('YatharthS/LuxTTS') + whisper-tiny——C++ 全用本地路径）。
  - **性能红利**：generate_cpu CPU RTF 0.32——去 Python 化后 .71 **纯 CPU 即实时**（GPU 可选加速），显存全释放。
- **M2 路线定夺** ✅（2027-01-01）：用户确认 luxcpu_same.wav「完全正常，音色也没问题」→ **选项 3 定案**（原生移植 LuxTTS 流水线）。
- **M2.5 声码器简化实证** ✅（同 seed=42 对照，长度均 126720）：
  - 变体 A（原生 24k：仅 backbone + 24k head，无 48k 机器）vs 生产等价（merged48k→24k）：**corr=0.999861，mean|diff|=0.00044**（-67dB，感知无差）；变体 B（24k→48k→24k 往返）corr=0.999985。
  - 结论：生产「48k 清晰度」对最终 24k 交付几乎无贡献（>12kHz 被重采样抗混叠丢弃，<12kHz 本就走 24k 路径）→ **C++ 声码器 = backbone + 24k head（Linear→1026 复数）+ C++ ISTFT（n_fft=1024/hop=256/win=1024/hann/center），原生 24k 输出**——砍掉 upsampler/head_48k/FFT crossover/48k 重采样。
  - 附带发现：**生产无 seed**（params.seed=42 挂配置从未应用，每次生成独立随机 take，用户接受）→ C++ 目标为分布等价（同音色质感），非位精确；x_0 噪声用 C++ RNG（统计等价）。

## 最终架构（选项 3 + 变体 A 简化）

**运行时（C++，零 Python）**：
```
文本 → [前端] tokens → text_encoder.onnx(ORT) → text_condition
     → [锚点采样器 ×4 步] fm_decoder.onnx(ORT) → pred_features [1,T',100]
     → permute/0.1 → vocoder_front.onnx(ORT: backbone+head线性) → 复数帧 [1,T',1026]
     → C++ ISTFT(hann/center) → 24k PCM → clamp(-1,1) → 音量匹配(prompt_rms<0.1 时缩放)
     → HTTP /tts_stream(int16 24kHz) / POST /tts / healthz
```
- 模型资产（models/）：text_encoder.onnx + fm_decoder.onnx（现有 fp32，I/O 已验证）、vocoder_front.onnx（导出）、tokens.txt、prompt.bin（离线固化：features/lens/tokens/rms）、前端词典数据、POLYPHONE_FIXES。
- **前端（text→tokens，移植清单）**：map_punctuations（替换表）→ get_segment（zh/en/other 字符分类切段，<>拼音[]标签）→ zh 段：cn2an an2cn（年=数字读/月日点分=数值读，需匹配规则集）→ 分词（**max-match pypinyin 短语词典 47152 条替代 jieba 349k 词典**——先 token 级 parity 验证，不足再升级）→ pypinyin TONE3 + tone_sandhi（不/一+三声变调规则移植）+ neutral_tone_with_five → seperate_pinyin（声母+0/韵母带调）→ en 段：espeak-ng 音素（C 库直链）→ tokens.txt 映射（OOV 跳过）。
- **prompt 编码（离线固化，export/encode_prompt.py）**：librosa 24k/5s 加载 → rms_norm(0.01) → MelSpectrogramFeatures(×0.1) → tokens(固定转写) → prompt.bin；运行期零 mel 提取。
- **采样器**：get_time_steps（t_shift*t/(1+(t_shift-1)*t)）+ 锚点循环（v→x₁_pred=x+(1-t)v、x₀_pred=x-tv、x=(1-t_next)x₀_pred+t_next·x₁_pred、末步吸附）；speed×1.3；C++ RNG 正态 x_0。
- **性能预期**：generate_cpu Python 参考 RTF 0.32（.71 CPU 16 线程）→ C++ 更快；.71 纯 CPU 实时，GPU 可选；X230 估 RTF 2-4（离线定位）。

## 执行阶段（验证驱动）

- **B 声码器导出** ✅（2027-01-01）：export/vocoder_export.py——加载 vocos.bin（load_models_cpu 同款）→ VocoderFront（backbone + head.out + exp/clip/cos/sin 幅度相位分解）→ torch.onnx.export（**dynamo=False 旧导出器，opset 17**——torch 2.16 新导出器的 Split num_outputs 属性 ORT 1.32 不识别）→ **vocoder_front.onnx 51.6MB**。Parity（参考音频 mel [1,100,326]）：torch head+ISTFT 全路径 vs ORT+numpy ISTFT：**max|diff|=5.76e-06、mean=2.01e-07、corr=1.00000000、长度 83200=83200——PASS**（远超 1e-3 门槛，float32 舍入级）。numpy ISTFT 即 C++ 实现参考（周期 hann/n_fft=1024/hop=256/center 裁剪/窗包络归一）。坑记录：VocosFbank.extract 返回 [B,L,100] 需 transpose 成 [B,100,L]；mel 约定=decode 的 permute 后 channel-first。
- **C C++ 骨架** ✅（2027-01-01）：src/{main.cpp, CMakeLists.txt}——单文件 CLI（Phase C 联调形态，服务化时重构）。ORT C++ v1.32.0（third_party/，与 venv Python 版一致）+ g++13/cmake3.28 构建通过。链路：prompt.bin/tokens.bin 加载 → text_encoder → 锚点采样器×4（t_shift=0.9/guidance=3.0/speed=1.3，mt19937 RNG x_0）→ permute/0.1 → vocoder_front → 自写 FFT/ISTFT（周期 hann/center/窗包络归一）→ clamp → 音量匹配（rms 0.0725<0.1 → ×0.725）→ float32 WAV。**首跑即通**：text_condition T_cond=822（=326 prompt+496 生成，与推算一致）→ pcm 126720 样本（5.28s）= Python 流水线输出长度精确一致。验证：① ASR 回环「现在是2026年12月31日下午3点15分，一共花费128.5元。」**逐字全对（15分正确，无 sherpa 时五分病灶）**；② 频谱扫描：25 处高频成分全在呼吸声级（rms 0.006-0.023，与生产流水线一致），**无 sherpa 式噪声突发**（rms 0.03-0.14）；③ 计时：3.1s wall（含模型加载）/5.28s 音频，908% CPU——实时有余。坑记录：prompt/tokens magic 字节数两侧不一致（11/9 vs 读 10/8）致解析错位；ORT 元数据 API nullptr 分配器段错误（LookupCustomMetadataMapAllocated）→ feat_dim 改硬编码 100+mels 交叉校验；Ort::Value move-only 不能 std::array{} 初始化（改 vector push_back）；AllocatedStringPtr 是 unique_ptr<char>。试听：auditions/out_cli.wav（X230）。**待用户耳朵终验**。
- **D 前端移植** ✅（2027-01-01 完成）：D-1 词典转储✅（export/convert_dicts.py：phrases 47152 / singles 44440（pinyin_dict 键为码点）/ syllables 1433（seperate_pinyin 预计算）/ jieba_words 349046 / tokens.txt / corpus.jsonl 黄金语料 20 句——含 POLYPHONE_FIXES 实际行为）；D-2 cn2an✅（**parity 15/15 满分**：六 pass 流水线 range/date/fraction/percent/celsius/number + 整数零处理/单位进位/一十修正 + direct 年读 + 全角半角）；D-3 中文路径✅；D-4 英文路径✅（见下）。**全语料 token parity 18/20（~99.7% token 级）**。
  - **关键修复**：① load 中 `std::move(phrase)` 后再读 phrase 算 max_phrase_len → 恒 0 → 分词全退单字（move 顺序 bug）；② split_segments 误用逐字符 split_parts → 合并段被打碎（Python re.split 捕获组语义=仅括号切分）→ 新增 split_brackets；③ 分词词典=pypinyin 短语词典不够（jieba 349k 覆盖 有所/五米/产品/一年 等组合）→ jieba_words 并集进 seg_dict。
  - **已知分歧（jieba HMM/规则怪癖，词典 max-match 不可复现，声学影响=罕见语境一声调差）**：① 「他一个人一本书」jieba HMM 造「人一」段（yi1 段末规则）vs 我方「人|一本」（yi4）；② 「$128.5」jieba 点五同段（三连音 dian2）vs 我方拆开（dian3）。
  - **语义实证记录**：pypinyin 默认词典 查查=zhāzhā（LuxTTS 原 bug 根因）；生产 POLYPHONE_FIXES 格式 [["cha",2],["cha",2]] 实际产生**无声调 cha**（neutral_tone_with_five → cha5 → ch0+a5）而非预期 cha2——生产「查查」实读轻声；luxtts.cpp parity 目标=生产实际行为（转储已含），格式 bug 单独上报用户决策；RE_HANS（converter 汉字判定）比 zipvoice is_chinese 宽（〇/扩展A/…9FFF）——〇（LLM 常写 二〇二六）走词典得 ling2；非汉字段 handle_nopinyin 原样透传（标点成 token）；变调=段内应用（lazy_pinyin(segs) 逐段语义实测）。
  - **D-4 英文路径** ✅（2027-01-01）：english.h/.cpp——EnglishTextNormalizer 全移植（20 缩写整词替换 + 数字链 comma/£/$/分数/小数/百分/序数/裸数字 + 年份特例四分支含 `.replace(", "," ")`）+ **inflect.number_to_words 移植**（尺度模式 billion/million/thousand 分组、余数≥100 逗号/<100 空格、group=2 年份模式、ordinal 末词变序数）+ **piper_phonemize 集成**（third_party/piper-phonemize/：libpiper_phonemize_core.so 932KB + c-api.h + espeak-ng-data 19MB——纯 C API PiperPhonemizeInitialize/Text/GetPhonemes(int32 码点)，与 Python 黄金输出同源代码库）。验证：**en normalize fuzz 342/342 满分**（年份 1900-2100 全覆盖 + 随机数 + 混排）；坑：piper 数据路径默认值 models/../../ 写错层级（应 ../）。
  - **全语料 parity 18/20**（token 级 ~99.7%）：仅剩 2 个已知分歧（jieba HMM 怪癖，各一声调差）。
  - **端到端验证** ✅：`luxtts-cli --text`（任意文本）→ 前端 66 tokens（=Python dump 精确一致）→ T_cond=822 → pcm 126720（5.28s，=Python 流水线精确一致）→ **ASR 回环逐字全对**。**纯 C++（零 Python）LuxTTS 全链路（前端+模型+采样器+声码器+ISTFT）打通**。
- **E 服务化**（待做）：HTTP 协议三端点（GET /tts_stream int16 24kHz 流式 / POST /tts WAV / GET /healthz，对齐 luxtts_server.py）+ systemd unit + .71:9014 测试端口与生产 9013 并行 A/B → 用户拍板切换（旧服务保留回滚）。
- **F（可选）X230 CPU** ✅ **实证通过（2027-01-01）**：资产传输（tar 379MB；坑：models 里 fm_decoder/text_encoder 是 symlink→tar 默认归档链接本身→X230 断链「Protobuf parsing failed」，改传实文件）；X230 构建 7.7s（gcc13.3+cmake3.28）；**全链路跑通无 SIGILL**（ORT 运行时调度兼容 Ivy Bridge AVX（无 AVX2）；前端代码 SSE2 基线安全）；前端「你好」→ n0 i2 h0 ao3 变调正确；合成 5.28s 音频 **RTF≈3.3（17.5s wall，2C/4T，309% CPU）**——离线/批量定位（非实时）；**ASR 回环逐字全对**；**与 .71 波形等价（同 seed=42）：corr=1.000000、mean|diff|=0.00000、max|diff|=0.0002**——平台无关性确认。试听：auditions/x230_test.wav。

## 生产对齐修复（2027-01-01，Phase E 期间）

**现象**：用户此前反馈 C++ 输出「语气稍有不同」+ 长度与生产 9013 不一致（长句 5.28s vs 6.08s、短句 1.03s vs 1.83s）。Phase E 服务化 E2E 对比暴露。

**根因（探针实证）**：仓库自带 text_encoder.onnx（官方 onnx_export.py 的 OnnxTextModel 包装）时长公式与生产 torch 路径不同：
- 自带版：`features_len = ceil(pl/ptl × (ptl+tl)/speed)`——无 +pl、tokens_len 用 cat 长度 → 长句 822 帧；
- 生产版（ZipVoiceDistill.sample → ratio_duration）：`L = pl + ceil(pl/ptl × tl/speed)` → 长句 897 帧。
其余语义一致（实证）：text_condition 构造（embed 前 S 行各重复 token_dur 次 + pad 行填充余数 ≡ 生产 gather avg+余数）；padding_mask 仅末行 True；**DistillDiffusionModel.forward 无 CFG 分支**（guidance 直通 fm_decoder 内部 embedding——此前读到的 CFG 代码是基类 DiffusionModel，生产用子类）；fm_decoder B=1 时 padding_mask 全 False ≡ 无 mask（自带 fm_decoder.onnx 无 padding_mask 输入，行为等价沿用）；text_condition 100 维（embed 192 → text_encoder 模块 → gather）。

**修复**：export/export_prod.py——复制官方 OnnxTextModel 结构 + 生产公式 + 额外输出 features_len 标量 → **text_encoder_prod.onnx（16.8MB）**。C++ 改动：session 换文件 + prompt_features_len 秩 [1]。

**验证闭环**：
- 长度精确对齐生产：长句 L=897→571 帧→**6.08s**（=生产）；短句 L=499→173→**1.83s**（=生产）；
- 图链路 vs torch generate()（同 seed=42）：**corr=1.00000000**，max|diff| 2.3e-4/4.7e-5；
- C++ CLI/server：ASR 回环**逐字全对**（长短句）；RTF 0.278/0.501（16 线程）；
- take 间波形不相关为**预期**（生产无 seed，每次独立随机 take；实证同模型不同 seed corr≈0，长度精确一致）——C++ vs 生产波形 corr≈0 非 bug。
- 试听：auditions/e2e_long.wav、e2e_short.wav（C++ 原生新 take）vs lux_same.wav（生产）——音色/韵律系统应一致，演绎不同。

## 环境（.71）

- ~/sherpa-venv：sherpa-onnx + soundfile（aliyun PyPI 镜像）；
- ~/playground/luxtts.cpp/models/：官方 zipvoice-distill-int8 模型 + vocos_24khz.onnx（GitHub releases 直下，.71 可达）；
- luxtts-venv（torch 2.16 + ort 1.32 + vocos/linacodec）保留——导出/对照用（构建期 Python，非运行依赖）。

## 目录

```
~/playground/luxtts.cpp/
├── REPORT.md    # 本文件（调研 + 计划）
├── models/      # sherpa 官方模型 + vocos（验证用）
├── export/      # （选项 2 时）声码器 ONNX 导出脚本
├── src/         # （M3 时）服务代码
└── tests/       # A/B 素材与回环脚本
```