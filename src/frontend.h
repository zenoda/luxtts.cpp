// luxtts.cpp frontend: text -> token ids (C++ port of the LuxTTS
// EmiliaTokenizer).
//
// Semantics mirror the Python reference (ysharma3501/LuxTTS
// zipvoice/tokenizer/):
//   preprocess_text = map_punctuations (punctuation replacement table)
//   get_segment: character classification (zh=U+4E00-9FA5 / en=ASCII letters /
//                <>pinyin / []tags / other) with segment merging
//   tokenize_ZH: cn2an(an2cn) -> segmentation -> per-character first reading
//                (phrase dict -> single-char dict) -> in-segment tone sandhi
//                (_third_tone / _bu / _yi) -> TONE3 validation -> initial+0 /
//                toned-final split (invalid readings pass through verbatim)
//   tokenize_EN: EnglishTextNormalizer + espeak-ng phonemes (english.h)
//   tokens.txt mapping, OOV tokens skipped
//
// Segmentation: max-match over the dumped pypinyin phrase dict (47k entries)
// plus jieba words (349k) — accepted at token-level parity vs the reference.
// Tone-sandhi context = within a segmented run (lazy_pinyin(segs) per-segment
// semantics, verified empirically).

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace luxtts {

struct FrontendDicts {
    std::unordered_map<std::string, std::vector<std::string>> phrases;  // phrase -> per-char first readings (TONE3)
    std::unordered_map<std::string, std::string> singles;               // char -> first reading (TONE3)
    std::unordered_map<std::string, std::vector<std::string>> syllables;  // TONE3 syllable -> token list
    std::unordered_map<std::string, int32_t> token2id;                  // token -> id
    std::unordered_set<std::string> seg_dict;                           // segmentation dict (jieba words + pypinyin phrases)
    size_t max_seg_len = 0;
};

class Frontend {
public:
    static Frontend load(const std::string & dict_dir);

    // Production semantics: texts_to_token_ids([text])[0]
    std::vector<int32_t> text_to_token_ids(const std::string & text) const;
    // Intermediate artifact (parity debugging)
    std::vector<std::string> text_to_tokens(const std::string & text) const;

    // Standalone port of cn2an.transform(text, "an2cn") (parity unit test)
    static std::string cn2an_an2cn(const std::string & text);

private:
    FrontendDicts dicts_;

    std::vector<std::pair<std::string, std::string>> get_segment(const std::string & text) const;
    std::vector<std::string> tokenize_zh(const std::string & text) const;
    std::vector<std::string> tokenize_en(const std::string & text) const;
    std::vector<std::string> segment_zh_run(const std::string & text) const;  // max-match segmentation
};

}  // namespace luxtts