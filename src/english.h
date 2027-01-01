// luxtts.cpp 英文前端：EnglishTextNormalizer 移植 + piper_phonemize（espeak-ng）音素化。
//
// 语义对照（Python 参考：~/LuxTTS/zipvoice/tokenizer/normalizer.py + piper_phonemize）：
//   normalize = expand_abbreviations（20 缩写、大小写不敏感整词替换）
//             + normalize_numbers（顺序：逗号数字 → £ → $ → 分数 → 小数 → 百分 → 序数 → 裸数字）
//   裸数字 _expand_number：1000<num<3000 年份特例（2000/2001-2009/%100==0/else group=2+去逗号），
//   其余 number_to_words(num, andword="")
//   音素化：phonemize_espeak(text, "en-us") → 句列表展平（tokenize_EN 的 reduce(x+y)）
//
// inflect 行为实证（2027-01-01 探针）：
//   101→"one hundred one"（andword=""）/ 1998→"one thousand, nine hundred and ninety-eight"
//   / 1100→"one thousand, one hundred"（余数≥100 逗号）/ 1001→"one thousand one"（余数<100 空格）
//   / 2026→"two thousand twenty-six" / group=2 年份模式：2005→"twenty, oh five"、1050→"ten, fifty"
//   / ordinal：three→third、twenty-one→twenty-first
//   _expand_number else 分支：number_to_words(num, andword="", zero="oh", group=2).replace(", ", " ")

#pragma once

#include <string>
#include <vector>

namespace luxtts {
namespace en {

// inflect.number_to_words 移植（andword/zero/group 参数对齐 inflect 约定）
std::string number_to_words(long long n, const std::string & andword = "and",
                            const std::string & zero = "", int group = 3);

// inflect.ordinal 移植（末词变序数：twenty-one→twenty-first）
std::string ordinal(const std::string & words);

// EnglishTextNormalizer.normalize 全移植
std::string normalize(const std::string & text);

// piper_phonemize：音素化（返回句列表，每句音素串列表；生产 tokenize_EN 展平）
// 需先初始化（PiperPhonemizeInitialize）；失败返回空。
std::vector<std::vector<std::string>> phonemize_espeak(const std::string & text,
                                                       const std::string & voice = "en-us");
void phonemize_init(const std::string & data_dir);

}  // namespace en
}  // namespace luxtts