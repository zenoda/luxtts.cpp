#!/usr/bin/env python3
"""Phase D-1：前端词典转储 + 黄金语料（构建期 Python；运行期 C++ 加载转储数据）。

转储内容（models/frontend/）：
  phrases.tsv   短语 → 逐字首读音（TONE3，空格分隔）——整段短语匹配用
  singles.tsv   单字 → 首读音（TONE3）——逐字回退用
  syllables.tsv TONE3 音节 → separate_pinyin 结果 token（逗号分隔）——预计算声母/韵母拆分
  tokens.txt    token 词表副本（359 项）
  corpus.jsonl  黄金语料：{text, jieba_segs, token_strings, token_ids}——C++ parity 对照

语义依据（实测确认）：
  - lazy_pinyin(segs, TONE3, tone_sandhi=True, neutral_tone_with_five=True)：逐段转换，
    段内变调（_third_tone 三连音/_bu/_yi），段间不变调；每字取首读音。
  - 词典已烘焙 一/不 的语境变调（一起=yìqǐ、不是=búshì）；POLYPHONE_FIXES 在 load 后生效
    （查查→chá chá），转储的是修正后词典。
  - tokenize_ZH：合法 TONE3（字母+1-5）→ seperate_pinyin（声母+0 / 韵母带调）；非法 → 原样透传。
"""
import json
import os
import re
import sys

sys.path.insert(0, "/home/chengda/LuxTTS")
import torch.jit as _jit

if not hasattr(_jit, "script"):
    _jit.script = _jit._script.script
if not hasattr(_jit, "trace"):
    _jit.trace = _jit._trace.trace

import pypinyin
from pypinyin import lazy_pinyin, Style, load_phrases_dict
from pypinyin.contrib.tone_convert import to_finals_tone3, to_initials

OUT_DIR = "/home/chengda/playground/luxtts.cpp/models/frontend"
os.makedirs(OUT_DIR, exist_ok=True)

# --- 生产 POLYPHONE_FIXES（与 ~/mate-services/luxtts_server.py 同步；漂移守卫见下） ---
# 格式：声调符号拼音（与 phrases_dict.json 一致）——[["cha", 2], ...] 旧格式实产无声调 cha（轻声），已修
POLYPHONE_FIXES = {"查查": [["chá"], ["chá"]]}
srv = open("/home/chengda/mate-services/luxtts_server.py", encoding="utf-8").read()
if "查查" not in srv:
    raise SystemExit("生产 POLYPHONE_FIXES 漂移——请同步 dump 脚本")
load_phrases_dict(POLYPHONE_FIXES)

# --- 词典转储 ---
# 短语词典：pypinyin phrases_dict（dict 形式 {phrase: [[c1读], [c2读], ...]}）
from pypinyin import phrases_dict as _pd_mod

phrase_src = _pd_mod.phrases_dict
single_src = None
from pypinyin import pinyin_dict as _pymod

single_src = _pymod.pinyin_dict

def to_tone3_seq(s: str) -> list:
    """整串逐字首读音 TONE3（lazy_pinyin 语义，neutral→5）。"""
    return lazy_pinyin(s, style=Style.TONE3, neutral_tone_with_five=True)

# 短语：phrase → 逐字首读音（TONE3）
with open(f"{OUT_DIR}/phrases.tsv", "w", encoding="utf-8") as f:
    n = 0
    for phrase in phrase_src:
        try:
            seq = to_tone3_seq(phrase)
        except Exception:
            continue
        if len(seq) != len(phrase):  # 非常规条目（非纯汉字等）跳过——C++ 侧走透传
            continue
        f.write(f"{phrase}\t{' '.join(seq)}\n")
        n += 1
    print(f"phrases: {n}")

# 单字：char → 首读音（TONE3）——pinyin_dict 键为 Unicode 码点（int），值为逗号分隔带调读音
with open(f"{OUT_DIR}/singles.tsv", "w", encoding="utf-8") as f:
    n = 0
    for code in single_src:
        ch = chr(code)
        try:
            r = to_tone3_seq(ch)
        except Exception:
            continue
        if len(r) != 1:
            continue
        f.write(f"{ch}\t{r[0]}\n")
        n += 1
    print(f"singles: {n}")

# 音节 → token 预计算（seperate_pinyin 语义：声母+0 / 韵母带调，neutral_5）
syllables = set()
for fn in ("phrases.tsv", "singles.tsv"):
    for line in open(f"{OUT_DIR}/{fn}", encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) == 2:
            syllables.update(parts[1].split())

valid = re.compile(r"^[a-zü]+[1-5]$")
with open(f"{OUT_DIR}/syllables.tsv", "w", encoding="utf-8") as f:
    for syl in sorted(syllables):
        toks = []
        if valid.match(syl):
            ini = to_initials(syl, strict=False)
            fin = to_finals_tone3(syl, strict=False, neutral_tone_with_five=True)
            if ini:
                toks.append(ini + "0")
            if fin:
                toks.append(fin)
        f.write(f"{syl}\t{','.join(toks)}\n")
    print(f"syllables: {len(syllables)}")

# tokens.txt 副本
import shutil

shutil.copy("/home/chengda/luxtts-models/tokens.txt", f"{OUT_DIR}/tokens.txt")

# --- jieba 词典（分词用——349k 词，覆盖 pypinyin 短语词典缺失常用组合） ---
import jieba
import os

jieba_dict = os.path.join(os.path.dirname(jieba.__file__), "dict.txt")
n = 0
with open(f"{OUT_DIR}/jieba_words.txt", "w", encoding="utf-8") as fw, \
     open(jieba_dict, encoding="utf-8") as fr:
    for line in fr:
        fields = line.split(" ")
        # 格式：word freq tag（word 可含空格——去掉末尾 freq+tag 两字段）
        if len(fields) >= 3 and fields[-2].isdigit() and fields[-1].isalpha():
            word = " ".join(fields[:-2])
        elif len(fields) >= 2:
            word = fields[0]
        else:
            continue
        if word:
            fw.write(word + "\n")
            n += 1
print(f"jieba words: {n}")

# --- 黄金语料 ---
import jieba
from zipvoice.tokenizer.tokenizer import EmiliaTokenizer

tok = EmiliaTokenizer(token_file="/home/chengda/luxtts-models/tokens.txt")
tok2id = tok.token2id
id2tok = {v: k for k, v in tok2id.items()}

CORPUS = [
    "好的，我马上为您处理。",
    "现在是2026年12月31日下午3点15分，一共花费128.5元。",
    "今天是二零二六年十二月三十一日下午三点十五分，一共花费一百二十八点五元。",
    "你去查查资料，查查字典，才能有所发现。",
    "温度3摄氏度，风速5米/秒，湿度87%。",
    "他的电话是13812345678，邮箱是 abc@example.com。",
    "第1名、第2名和第3名都已确认。",
    "我们一定一起去，看一看就明白了。",
    "不是这样的，你 misunderstood the question。",
    "这个产品的价格是$128.5，约合890元。",
    "机器学习是人工智能的一个分支领域。",
    "请帮我查一下明天的天气预报，谢谢！",
    "系统将于2027年1月1日0点5分进行维护，预计持续30分钟。",
    "他一个人一本书看了三天三夜。",
    "不但如此，反而更加严重了。",
    "一会儿去图书馆，一会儿去体育馆。",
    "I think this is a good idea, let's try it.",
    "USB 3.0 接口支持最高 5Gbps 的传输速率。",
    "你好吗？我很好，谢谢。",
    "银行年利率2.75%，存1万元一年利息275元。",
]

with open(f"{OUT_DIR}/corpus.jsonl", "w", encoding="utf-8") as f:
    for text in CORPUS:
        segs = list(jieba.cut(text))
        token_strings = tok.texts_to_tokens([text])[0]
        token_ids = tok.texts_to_token_ids([text])[0]
        f.write(json.dumps({
            "text": text,
            "jieba_segs": segs,
            "token_strings": token_strings,
            "token_ids": token_ids,
        }, ensure_ascii=False) + "\n")
print(f"corpus: {len(CORPUS)} 句")
print(f"dumped to {OUT_DIR}")