// luxtts.cpp 前端：文本 → token ids（LuxTTS EmiliaTokenizer 的 C++ 移植）。
//
// 语义对照（Python 参考：~/LuxTTS/zipvoice/tokenizer/）：
//   preprocess_text = map_punctuations（标点替换表）
//   get_segment：字符分类（zh=U+4E00-9FA5 / en=ASCII 字母 / <>拼音 / []标签 / other）切段合并
//   tokenize_ZH：cn2an(an2cn) → 分词 → 逐字首读音（短语词典→单字词典）→ 段内变调
//                （_third_tone 三连音 / _bu / _yi）→ TONE3 校验 → 声母+0/韵母拆分（非法原样透传）
//   tokenize_EN：EnglishTextNormalizer + espeak-ng 音素（Phase D-4，当前桩）
//   tokens.txt 映射，OOV 跳过
//
// 分词策略：max-match pypinyin 短语词典（47152 条）替代 jieba（349k）——token 级 parity 验收。
// 变调上下文 = 分词段内（实测 lazy_pinyin(segs) 逐段转换语义）。

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace luxtts {

struct FrontendDicts {
    std::unordered_map<std::string, std::vector<std::string>> phrases;  // 短语 → 逐字 TONE3 读音
    std::unordered_map<std::string, std::string> singles;               // 单字 → TONE3 首读音
    std::unordered_map<std::string, std::vector<std::string>> syllables;  // TONE3 音节 → token 列表
    std::unordered_map<std::string, int32_t> token2id;                  // token → id
    std::unordered_set<std::string> seg_dict;                           // 分词词典（jieba 词 + pypinyin 短语）
    size_t max_seg_len = 0;
};

class Frontend {
public:
    static Frontend load(const std::string & dict_dir);

    // 生产语义：texts_to_token_ids([text])[0]
    std::vector<int32_t> text_to_token_ids(const std::string & text) const;
    // 中间产物（parity 调试用）
    std::vector<std::string> text_to_tokens(const std::string & text) const;

    // cn2an.transform(text, "an2cn") 独立移植（parity 单测用）
    static std::string cn2an_an2cn(const std::string & text);

private:
    FrontendDicts dicts_;

    std::vector<std::pair<std::string, std::string>> get_segment(const std::string & text) const;
    std::vector<std::string> tokenize_zh(const std::string & text) const;
    std::vector<std::string> tokenize_en(const std::string & text) const;  // 桩：Phase D-4
    std::vector<std::string> segment_zh_run(const std::string & text) const;  // max-match 分词
};

}  // namespace luxtts