// luxtts.cpp English frontend implementation — semantics and empirical
// probes documented in english.h.

#include "english.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

// piper_phonemize C API (csukuangfj/piper-phonemize; subset declaration of c-api.h)
extern "C" {
struct PiperPhonemizeResult;
int32_t PiperPhonemizeInitialize(const char * data_dir);
struct PiperPhonemizeResult * PiperPhonemizeText(const char * text, const char * voice);
int32_t PiperPhonemizeResultGetNumSentences(const struct PiperPhonemizeResult * result);
int32_t PiperPhonemizeResultGetNumPhonemes(const struct PiperPhonemizeResult * result, int32_t sentence_id);
const int32_t * PiperPhonemizeResultGetPhonemes(const struct PiperPhonemizeResult * result, int32_t sentence_id);
void PiperPhonemizeDestroyResult(struct PiperPhonemizeResult * result);
}

namespace luxtts {
namespace en {

namespace {

const char * kOnes[20] = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
                          "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
                          "sixteen", "seventeen", "eighteen", "nineteen"};
const char * kTens[10] = {"", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
                          "eighty", "ninety"};

// <100: twenty-one hyphenation
std::string under_100(long long g) {
    if (g < 20) return kOnes[g];
    std::string w = kTens[g / 10];
    if (g % 10) w += "-" + std::string(kOnes[g % 10]);
    return w;
}

// intra-group words below 100 (used by group_words)
std::string group_words_lt100(long long g) { return under_100(g); }

// 1-999 group wording: "nine hundred and ninety-eight" (andword inserted between hundred and remainder)
std::string group_words(long long g, const std::string & andword) {
    if (g >= 100) {
        std::string w = std::string(kOnes[g / 100]) + " hundred";
        long long r = g % 100;
        if (r) {
            w += andword.empty() ? " " + group_words_lt100(r)
                                 : " " + andword + " " + group_words_lt100(r);
        }
        return w;
    }
    return group_words_lt100(g);
}

std::string join(const std::string & a, const std::string & b, const std::string & sep) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    return a + sep + b;
}

}  // namespace

std::string number_to_words(long long n, const std::string & andword, const std::string & zero,
                            int group) {
    if (n == 0) return "zero";
    if (group == 2) {
        // year mode: two-digit groups from the right, joined with ", ";
        // leading zero group -> zero ("oh five")
        std::vector<long long> groups;
        long long v = n;
        while (v > 0) {
            groups.push_back(v % 100);
            v /= 100;
        }
        std::reverse(groups.begin(), groups.end());
        std::string out;
        for (long long g : groups) {
            std::string w;
            if (g == 0) {
                w = zero.empty() ? "" : (zero + " " + zero);
            } else if (g < 10 && !zero.empty()) {
                w = zero + " " + std::string(kOnes[g]);
            } else {
                w = under_100(g);
            }
            if (!w.empty()) out = join(out, w, ", ");
        }
        return out;
    }
    // default scale mode: billion/million/thousand + units group;
    // joining rule verified empirically: remainder group >=100 -> ", "; <100 -> " "; remainder 0 -> none
    static const struct { long long v; const char * name; } kScales[] = {
        {1000000000LL, "billion"}, {1000000LL, "million"}, {1000LL, "thousand"}};
    std::string out;
    long long rest = n;
    for (const auto & s : kScales) {
        long long g = (rest / s.v) % 1000;
        rest %= s.v;
        if (g) out = join(out, group_words(g, andword) + std::string(" ") + s.name, ", ");
    }
    if (rest > 0) {
        std::string sep = (rest < 100) ? " " : ", ";
        out = join(out, group_words(rest, andword), sep);
    }
    return out;
}

std::string ordinal(const std::string & words) {
    // last word becomes ordinal (compound words change only the last: twenty-one -> twenty-first)
    static const std::unordered_map<std::string, std::string> kIrregular = {
        {"one", "first"}, {"two", "second"}, {"three", "third"}, {"five", "fifth"},
        {"eight", "eighth"}, {"nine", "ninth"}, {"twelve", "twelfth"},
    };
    auto ord1 = [](const std::string & w) -> std::string {
        auto it = kIrregular.find(w);
        if (it != kIrregular.end()) return it->second;
        if (!w.empty() && w.back() == 'y') {
            return w.substr(0, w.size() - 1) + "ieth";  // twenty -> twentieth
        }
        if (!w.empty() && w.back() == 'e' && (w == "nine" || w == "eight")) return w + "th";
        return w + "th";
    };
    // find the last word (space- or hyphen-separated)
    size_t cut = words.find_last_of(" -");
    if (cut == std::string::npos) return ord1(words);
    return words.substr(0, cut + 1) + ord1(words.substr(cut + 1));
}

// ---------- EnglishTextNormalizer ----------

namespace {

// abbreviation table (expand_abbreviations: case-insensitive whole-word replacement, replacement lowercased)
const std::pair<const char *, const char *> kAbbrev[] = {
    {"mrs", "misess"}, {"mr", "mister"}, {"dr", "doctor"}, {"st", "saint"},
    {"co", "company"}, {"jr", "junior"}, {"maj", "major"}, {"gen", "general"},
    {"drs", "doctors"}, {"rev", "reverend"}, {"lt", "lieutenant"}, {"hon", "honorable"},
    {"sgt", "sergeant"}, {"capt", "captain"}, {"esq", "esquire"}, {"ltd", "limited"},
    {"col", "colonel"}, {"ft", "fort"}, {"etc", "et cetera"}, {"btw", "by the way"},
};

std::string lower_ascii(const std::string & s) {
    std::string out = s;
    for (auto & c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool is_word_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '\'';
}

std::string expand_abbreviations(const std::string & text) {
    std::string out;
    size_t i = 0;
    while (i < text.size()) {
        if (std::isalpha(static_cast<unsigned char>(text[i]))) {
            size_t j = i;
            while (j < text.size() && is_word_char(text[j])) ++j;
            std::string word = text.substr(i, j - i);
            std::string lw = lower_ascii(word);
            const char * repl = nullptr;
            for (const auto & kv : kAbbrev) {
                if (lw == kv.first) { repl = kv.second; break; }
            }
            // whole-word boundary check (\b semantics): non-word chars on both sides
            bool boundary = (i == 0 || !is_word_char(text[i - 1])) &&
                            (j >= text.size() || !is_word_char(text[j]));
            if (repl && boundary) {
                out += repl;
            } else {
                out += word;
            }
            i = j;
        } else {
            out += text[i];
            ++i;
        }
    }
    return out;
}

std::string to_str(long long n) { return std::to_string(n); }

// _expand_dollars: $X[.Y] -> " X dollar(s)[, Y cent(s)] "
std::string expand_dollars(const std::string & match) {
    // match includes '$'; take the numeric part
    std::string body = match.substr(1);
    std::vector<std::string> parts;
    size_t start = 0;
    for (size_t i = 0; i <= body.size(); ++i) {
        if (i == body.size() || body[i] == '.') {
            parts.push_back(body.substr(start, i - start));
            start = i + 1;
        }
    }
    if (parts.size() > 2) return " " + match + " dollars ";
    long long dollars = !parts[0].empty() ? std::stoll(parts[0]) : 0;
    long long cents = (parts.size() > 1 && !parts[1].empty()) ? std::stoll(parts[1]) : 0;
    auto dollar_word = dollars == 1 ? "dollar" : "dollars";
    auto cent_word = cents == 1 ? "cent" : "cents";
    if (dollars && cents) return " " + to_str(dollars) + " " + dollar_word + ", " + to_str(cents) + " " + cent_word + " ";
    if (dollars) return " " + to_str(dollars) + " " + dollar_word + " ";
    if (cents) return " " + to_str(cents) + " " + cent_word + " ";
    return " zero dollars ";
}

// fraction_to_words
std::string fraction_to_words(long long num, long long den) {
    if (num == 1 && den == 2) return " one half ";
    if (num == 1 && den == 4) return " one quarter ";
    if (den == 2) return " " + number_to_words(num) + " halves ";
    if (den == 4) return " " + number_to_words(num) + " quarters ";
    return " " + number_to_words(num) + " " + ordinal(number_to_words(den)) + " ";
}

// _expand_number (year special cases + number_to_words)
std::string expand_number(const std::string & digits) {
    long long num = std::stoll(digits);
    std::string out;
    if (num > 1000 && num < 3000) {
        if (num == 2000) {
            out = " two thousand ";
        } else if (num > 2000 && num < 2010) {
            out = " two thousand " + number_to_words(num % 100) + " ";
        } else if (num % 100 == 0) {
            out = " " + number_to_words(num / 100) + " hundred ";
        } else {
            std::string w = number_to_words(num, "", "oh", 2);
            // .replace(", ", " ")
            std::string replaced;
            size_t i = 0;
            while (i < w.size()) {
                if (w.compare(i, 2, ", ") == 0) {
                    replaced += " ";
                    i += 2;
                } else {
                    replaced += w[i];
                    ++i;
                }
            }
            out = " " + replaced + " ";
        }
    } else {
        out = " " + number_to_words(num, "") + " ";
    }
    return out;
}

bool is_digit(char c) { return c >= '0' && c <= '9'; }

// generic scan-and-replace: apply(text, matcher) — matcher tries to match at
// pos; on success fills (end, replacement)
template <typename F>
std::string scan_replace(const std::string & text, F matcher) {
    std::string out;
    size_t i = 0;
    while (i < text.size()) {
        size_t end;
        std::string repl;
        if (matcher(text, i, end, repl)) {
            out += repl;
            i = end;
        } else {
            out += text[i];
            ++i;
        }
    }
    return out;
}

}  // namespace

std::string normalize(const std::string & text) {
    std::string t = expand_abbreviations(text);

    // a. comma_number: [0-9][0-9,]+[0-9] -> strip commas
    t = scan_replace(t, [](const std::string & s, size_t i, size_t & end, std::string & repl) {
        if (!is_digit(s[i])) return false;
        size_t j = i;
        while (j < s.size() && (is_digit(s[j]) || s[j] == ',')) ++j;
        // must look like digits...comma...digits (at least one comma, ends with a digit)
        if (j - i >= 3 && s[j - 1] != ',' ) {
            std::string run = s.substr(i, j - i);
            if (run.find(',') != std::string::npos && s[j - 1] != ',') {
                std::string stripped;
                for (char c : run) if (c != ',') stripped += c;
                repl = stripped;
                end = j;
                return true;
            }
        }
        return false;
    });

    // b. pounds: £([0-9,]*[0-9]+) -> "\1 pounds"
    t = scan_replace(t, [](const std::string & s, size_t i, size_t & end, std::string & repl) {
        if (s.compare(i, 2, "\xc2\xa3") != 0) return false;  // £
        size_t j = i + 2;
        size_t last_digit = j;
        while (j < s.size() && (is_digit(s[j]) || s[j] == ',')) {
            if (is_digit(s[j])) last_digit = j;
            ++j;
        }
        if (last_digit == j) return false;
        std::string num = s.substr(i + 2, last_digit - (i + 2) + 1);
        repl = num + " pounds";
        end = j;
        return true;
    });

    // c. dollars: $([0-9.,]*[0-9]+) -> expand_dollars
    t = scan_replace(t, [](const std::string & s, size_t i, size_t & end, std::string & repl) {
        if (s[i] != '$') return false;
        size_t j = i + 1;
        size_t last_digit = j;
        while (j < s.size() && (is_digit(s[j]) || s[j] == '.' || s[j] == ',')) {
            if (is_digit(s[j])) last_digit = j;
            ++j;
        }
        if (last_digit == j) return false;
        repl = expand_dollars(s.substr(i, last_digit - i + 1));
        end = last_digit + 1;
        return true;
    });

    // d. fraction: ([0-9]+)/([0-9]+) -> fraction_to_words
    t = scan_replace(t, [](const std::string & s, size_t i, size_t & end, std::string & repl) {
        if (!is_digit(s[i])) return false;
        size_t j = i;
        while (j < s.size() && is_digit(s[j])) ++j;
        if (j >= s.size() || s[j] != '/') return false;
        size_t k = j + 1;
        size_t k2 = k;
        while (k2 < s.size() && is_digit(s[k2])) ++k2;
        if (k2 == k) return false;
        long long num = std::stoll(s.substr(i, j - i));
        long long den = std::stoll(s.substr(k, k2 - k));
        repl = fraction_to_words(num, den);
        end = k2;
        return true;
    });

    // e. decimal: ([0-9]+\.[0-9]+) -> replace "." with " point "
    t = scan_replace(t, [](const std::string & s, size_t i, size_t & end, std::string & repl) {
        if (!is_digit(s[i])) return false;
        size_t j = i;
        while (j < s.size() && is_digit(s[j])) ++j;
        if (j >= s.size() || s[j] != '.') return false;
        size_t k = j + 1;
        size_t k2 = k;
        while (k2 < s.size() && is_digit(s[k2])) ++k2;
        if (k2 == k) return false;
        repl = s.substr(i, j - i) + " point " + s.substr(j + 1, k2 - j - 1);
        end = k2;
        return true;
    });

    // f. percent: ([0-9.,]*[0-9]+%) -> replace "%" with " percent "
    t = scan_replace(t, [](const std::string & s, size_t i, size_t & end, std::string & repl) {
        if (!is_digit(s[i]) && s[i] != '.') return false;
        size_t j = i;
        size_t last_digit = j;
        while (j < s.size() && (is_digit(s[j]) || s[j] == ',' || s[j] == '.')) {
            if (is_digit(s[j])) last_digit = j;
            ++j;
        }
        if (j >= s.size() || s[j] != '%') return false;
        if (last_digit == i) return false;
        std::string num = s.substr(i, last_digit - i + 1);
        repl = num + " percent ";
        end = j + 1;
        return true;
    });

    // g. ordinal: [0-9]+(st|nd|rd|th) -> number_to_words + ordinal
    t = scan_replace(t, [](const std::string & s, size_t i, size_t & end, std::string & repl) {
        if (!is_digit(s[i])) return false;
        size_t j = i;
        while (j < s.size() && is_digit(s[j])) ++j;
        if (j == i) return false;
        std::string suf2 = (j + 2 <= s.size()) ? s.substr(j, 2) : "";
        if (suf2 != "st" && suf2 != "nd" && suf2 != "rd" && suf2 != "th") return false;
        long long num = std::stoll(s.substr(i, j - i));
        repl = " " + ordinal(number_to_words(num)) + " ";
        end = j + 2;
        return true;
    });

    // h. number: [0-9]+ -> expand_number
    t = scan_replace(t, [](const std::string & s, size_t i, size_t & end, std::string & repl) {
        if (!is_digit(s[i])) return false;
        size_t j = i;
        while (j < s.size() && is_digit(s[j])) ++j;
        repl = expand_number(s.substr(i, j - i));
        end = j;
        return true;
    });

    return t;
}

// ---------- piper_phonemize ----------

namespace {
bool g_phonemize_inited = false;
}

void phonemize_init(const std::string & data_dir) {
    if (g_phonemize_inited) return;
    PiperPhonemizeInitialize(data_dir.c_str());
    g_phonemize_inited = true;
}

std::vector<std::vector<std::string>> phonemize_espeak(const std::string & text,
                                                       const std::string & voice) {
    std::vector<std::vector<std::string>> out;
    if (!g_phonemize_inited) return out;
    auto * result = PiperPhonemizeText(text.c_str(), voice.c_str());
    if (!result) return out;
    int32_t n_sent = PiperPhonemizeResultGetNumSentences(result);
    for (int32_t s = 0; s < n_sent; ++s) {
        int32_t n_ph = PiperPhonemizeResultGetNumPhonemes(result, s);
        const int32_t * ph = PiperPhonemizeResultGetPhonemes(result, s);
        std::vector<std::string> sentence;
        for (int32_t i = 0; i < n_ph; ++i) {
            uint32_t cp = static_cast<uint32_t>(ph[i]);
            // code point -> UTF-8 (same logic as utf8_encode)
            std::string u;
            if (cp < 0x80) u += static_cast<char>(cp);
            else if (cp < 0x800) {
                u += static_cast<char>(0xC0 | (cp >> 6));
                u += static_cast<char>(0x80 | (cp & 0x3F));
            } else if (cp < 0x10000) {
                u += static_cast<char>(0xE0 | (cp >> 12));
                u += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                u += static_cast<char>(0x80 | (cp & 0x3F));
            } else {
                u += static_cast<char>(0xF0 | (cp >> 18));
                u += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
                u += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                u += static_cast<char>(0x80 | (cp & 0x3F));
            }
            sentence.push_back(u);
        }
        out.push_back(std::move(sentence));
    }
    PiperPhonemizeDestroyResult(result);
    return out;
}

}  // namespace en
}  // namespace luxtts