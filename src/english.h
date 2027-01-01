// luxtts.cpp English frontend: EnglishTextNormalizer port + piper_phonemize
// (espeak-ng) phonemization.
//
// Semantics mirror the Python reference (ysharma3501/LuxTTS
// zipvoice/tokenizer/normalizer.py + piper_phonemize):
//   normalize = expand_abbreviations (20 abbreviations, case-insensitive
//               whole-word replacement)
//             + normalize_numbers (order: comma numbers -> £ -> $ -> fractions
//               -> decimals -> percent -> ordinals -> bare numbers)
//   bare numbers _expand_number: year special cases for 1000<n<3000
//               (2000 / 2001-2009 / %100==0 / else group=2 + strip commas),
//               otherwise number_to_words(num, andword="")
//   phonemization: phonemize_espeak(text, "en-us") -> flatten sentence list
//               (reduce(x+y) in tokenize_EN)
//
// inflect behavior verified empirically (2027-01-01 probes):
//   101 -> "one hundred one" (andword="") / 1998 -> "one thousand, nine hundred and ninety-eight"
//   / 1100 -> "one thousand, one hundred" (remainder >=100: comma) / 1001 -> "one thousand one" (remainder <100: space)
//   / 2026 -> "two thousand twenty-six" / group=2 year mode: 2005 -> "twenty, oh five", 1050 -> "ten, fifty"
//   / ordinal: three -> third, twenty-one -> twenty-first
//   _expand_number else branch: number_to_words(num, andword="", zero="oh", group=2).replace(", ", " ")

#pragma once

#include <string>
#include <vector>

namespace luxtts {
namespace en {

// Port of inflect.number_to_words (andword/zero/group parameters aligned with inflect conventions)
std::string number_to_words(long long n, const std::string & andword = "and",
                            const std::string & zero = "", int group = 3);

// Port of inflect.ordinal (last word becomes ordinal: twenty-one -> twenty-first)
std::string ordinal(const std::string & words);

// Full port of EnglishTextNormalizer.normalize
std::string normalize(const std::string & text);

// piper_phonemize: phonemize (returns list of sentences, each a list of
// phoneme strings; production tokenize_EN flattens); must be initialized
// first (PiperPhonemizeInitialize); returns empty on failure.
std::vector<std::vector<std::string>> phonemize_espeak(const std::string & text,
                                                       const std::string & voice = "en-us");
void phonemize_init(const std::string & data_dir);

}  // namespace en
}  // namespace luxtts