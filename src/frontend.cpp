// luxtts.cpp 前端实现——LuxTTS EmiliaTokenizer 的 C++ 移植（语义细节见 frontend.h）。
// parity 基准：models/frontend/corpus.jsonl（生产前端黄金输出，含 POLYPHONE_FIXES 实际行为）。

#include "frontend.h"

#include "english.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace luxtts {
namespace {

// ---------- UTF-8 ----------

std::vector<uint32_t> utf8_decode(const std::string & s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
        uint8_t c = static_cast<uint8_t>(s[i]);
        uint32_t cp;
        int n;
        if (c < 0x80) { cp = c; n = 1; }
        else if ((c >> 5) == 0x6) { cp = c & 0x1F; n = 2; }
        else if ((c >> 4) == 0xE) { cp = c & 0x0F; n = 3; }
        else if ((c >> 3) == 0x1E) { cp = c & 0x07; n = 4; }
        else { cp = c; n = 1; }  // 非法字节按原样通过
        for (int k = 1; k < n && i + static_cast<size_t>(k) < s.size(); ++k) {
            cp = (cp << 6) | (static_cast<uint8_t>(s[i + k]) & 0x3F);
        }
        out.push_back(cp);
        i += static_cast<size_t>(n);
    }
    return out;
}

std::string utf8_encode(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
    return out;
}

bool is_cjk(uint32_t cp) { return cp >= 0x4E00 && cp <= 0x9FA5; }  // zipvoice is_chinese（get_segment 用）

// pypinyin RE_HANS（converter 汉字判定——比 zipvoice is_chinese 宽：〇/扩展A/…9FFF）
bool is_han_re_hans(uint32_t cp) {
    return cp == 0x3007                                    // 〇
        || (cp >= 0x3400 && cp <= 0x4DBF)                  // CJK 扩展 A
        || (cp >= 0x4E00 && cp <= 0x9FFF)                  // CJK 基本
        || (cp >= 0xE815 && cp <= 0xE864)
        || cp == 0xFA18
        || (cp >= 0x31350 && cp <= 0x32389);
}

bool is_ascii_alpha(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

// Python str.replace 语义（单次扫描、非重叠、从左到右）
std::string py_replace(const std::string & s, const std::string & from, const std::string & to) {
    if (from.empty()) return s;
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (s.compare(i, from.size(), from) == 0) {
            out += to;
            i += from.size();
        } else {
            out += s[i];
            ++i;
        }
    }
    return out;
}

// Python str.strip("零") 语义（首尾裁剪码点 零 U+96F6）
std::string py_strip_zero(const std::string & s) {
    auto cps = utf8_decode(s);
    size_t head = 0, tail = cps.size();
    while (head < tail && cps[head] == 0x96F6) ++head;
    while (tail > head && cps[tail - 1] == 0x96F6) --tail;
    std::string out;
    for (size_t i = head; i < tail; ++i) out += utf8_encode(cps[i]);
    return out;
}

// ---------- cn2an ----------

const char * kNumLow[10] = {"零", "一", "二", "三", "四", "五", "六", "七", "八", "九"};
// UNIT_LOW_ORDER_AN2CN（16 位位置单位）
const char * kUnitOrder[16] = {"", "十", "百", "千", "万", "十", "百", "千",
                               "亿", "十", "百", "千", "万", "十", "百", "千"};

std::string cn2an_integer_convert(const std::string & digits_in) {
    std::string digits = digits_in;
    // 去前导零（str(int(data))）
    size_t z = 0;
    while (z + 1 < digits.size() && digits[z] == '0') ++z;
    digits = digits.substr(z);
    const int len = static_cast<int>(digits.size());
    if (len > 16) throw std::runtime_error("integer too long");  // 超长 → 调用方回退原文
    std::string out;
    for (int i = 0; i < len; ++i) {
        int d = digits[static_cast<size_t>(i)] - '0';
        int pos = len - i - 1;  // UNIT_LOW_ORDER 位置
        if (d) {
            out += kNumLow[d];
            out += kUnitOrder[pos];
        } else {
            if (pos % 4 == 0) {
                out += kNumLow[0];
                out += kUnitOrder[pos];
            }
            if (i > 0 && !out.empty()) {
                // Python: output_an[-1] != "零"——末码点比较
                auto cps = utf8_decode(out);
                bool last_zero = !cps.empty() && cps.back() == 0x96F6;
                if (!last_zero) out += kNumLow[0];
            }
        }
    }
    // 后处理链（Python str.replace 单次语义）
    out = py_replace(out, "零零", "零");
    out = py_replace(out, "零万", "万");
    out = py_replace(out, "零亿", "亿");
    out = py_replace(out, "亿万", "亿");
    out = py_strip_zero(out);
    // ([万亿])零([一二三四五六七八九壹贰叁肆伍陆柒捌玖][千仟]) → \1\2（删中间 零）
    {
        std::string res;
        auto cps = utf8_decode(out);
        static const uint32_t kDigits[] = {0x4E00, 0x4E8C, 0x4E09, 0x56DB, 0x4E94, 0x516D,
                                           0x4E03, 0x516B, 0x4E5D,                   // 一二三四五六七八九
                                           0x58F9, 0x8D30, 0x53C3, 0x9678, 0x67D2,   // 壹贰叁陆柒
                                           0x8086, 0x4F0D, 0x634C, 0x7396};          // 肆伍玖（近似集）
        for (size_t i = 0; i < cps.size();) {
            uint32_t c = cps[i];
            bool wan_yi = (c == 0x4E07 || c == 0x4EBF);
            bool drop = false;
            // regex: ([万亿])零([一二三四五六七八九壹贰叁肆伍陆柒捌玖][千仟]) → \1\2
            // cps[i]=万/亿, cps[i+1]=零, cps[i+2]=数字, cps[i+3]=千/仟；删 零 保留其余
            if (wan_yi && i + 3 < cps.size() && cps[i + 1] == 0x96F6) {
                bool d_ok = false;
                for (uint32_t v : kDigits) if (cps[i + 2] == v) { d_ok = true; break; }
                drop = d_ok && (cps[i + 3] == 0x5343 || cps[i + 3] == 0x4EDF);
            }
            if (drop) {
                res += utf8_encode(c);            // \1：万/亿
                res += utf8_encode(cps[i + 2]);   // \2：数字
                res += utf8_encode(cps[i + 3]);   // \2：千/仟
                i += 4;
                continue;
            }
            res += utf8_encode(c);
            ++i;
        }
        out = res;
    }
    // 「一十」开头 → 去「一」
    if (out.size() >= 6 && out.compare(0, 6, utf8_encode(0x4E00) + utf8_encode(0x5341)) == 0) {
        out = out.substr(utf8_encode(0x4E00).size());
    }
    if (out.empty()) out = "零";
    return out;
}

std::string cn2an_decimal_convert(const std::string & dec) {
    std::string d = dec.size() > 16 ? dec.substr(0, 16) : dec;
    std::string out = "点";
    for (char c : d) out += kNumLow[c - '0'];
    return out;
}

std::string cn2an_direct(const std::string & s) {
    std::string out;
    for (char c : s) {
        if (c == '.') out += "点";
        else if (c >= '0' && c <= '9') out += kNumLow[c - '0'];
        else out += c;
    }
    return out;
}

// an2cn(number_str, mode)：mode "low"（值读）或 "direct"（逐字读，年用）
std::string an2cn_one(const std::string & num, const std::string & mode) {
    if (num.empty()) throw std::runtime_error("empty number");
    std::string sign;
    std::string s = num;
    if (s[0] == '-') {
        sign = "负";
        s = s.substr(1);
    }
    int dots = 0;
    for (char c : s) {
        if (!(c >= '0' && c <= '9') && c != '.') throw std::runtime_error("invalid char");
        if (c == '.') ++dots;
    }
    if (dots > 1) throw std::runtime_error("multiple dots");  // Python len(split)>2 raise → 回退原文
    if (mode == "direct") return sign + cn2an_direct(s);
    size_t dot = s.find('.');
    std::string out;
    if (dot == std::string::npos) {
        out = cn2an_integer_convert(s);
    } else {
        out = cn2an_integer_convert(s.substr(0, dot)) + cn2an_decimal_convert(s.substr(dot + 1));
    }
    return sign + out;
}

// 量词表（range 前瞻用）
const char * kMeasureWords[] = {"斤", "克", "千克", "公斤", "吨", "米", "厘米", "毫米", "公里",
                                "升", "毫升", "元", "角", "分", "个", "只", "条", "张", "块",
                                "瓶", "杯", "份", "本", "辆", "台", "匹", "头", "位", "亩",
                                "小时", "分钟", "秒", "天", "半"};

bool starts_with_measure(const std::string & text, size_t pos) {
    std::string rest = text.substr(pos);
    for (const char * w : kMeasureWords) {
        size_t wl = std::strlen(w);
        if (rest.compare(0, wl, w) == 0) return true;
    }
    return false;
}

// 扫描数字串 \d+(\.\d+)?，[start,end)；无匹配返回 false
bool scan_number(const std::string & s, size_t pos, size_t & start, size_t & end) {
    start = pos;
    size_t i = pos;
    if (i >= s.size() || !(s[i] >= '0' && s[i] <= '9')) return false;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    if (i < s.size() && s[i] == '.' && i + 1 < s.size() && s[i + 1] >= '0' && s[i + 1] <= '9') {
        ++i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    end = i;
    return true;
}

bool cjk_at(const std::string & s, size_t pos, uint32_t target) {
    if (pos >= s.size()) return false;
    auto cps = utf8_decode(s.substr(pos, 4));
    return !cps.empty() && cps[0] == target;
}

std::string cn2an_an2cn_impl(const std::string & text) {
    // 全角→半角（数字/点/横线；proces full_angle_to_half_angle 常用子集）
    std::string s = text;
    {
        std::string out;
        auto cps = utf8_decode(s);
        for (uint32_t cp : cps) {
            if (cp >= 0xFF10 && cp <= 0xFF19) out += static_cast<char>('0' + (cp - 0xFF10));
            else if (cp == 0xFF0E) out += '.';
            else if (cp == 0xFF0D) out += '-';
            else out += utf8_encode(cp);
        }
        s = out;
    }

    // pass 1: range \d+(\.\d+)?-\d+(\.\d+)?(?=量词) → low(start)到low(end)
    {
        std::string out;
        size_t i = 0;
        while (i < s.size()) {
            size_t a0, a1;
            bool matched = false;
            if (scan_number(s, i, a0, a1) && a1 < s.size() && s[a1] == '-') {
                size_t t = a1 + 1;
                size_t b0, b1;
                if (scan_number(s, t, b0, b1) && b0 == t && starts_with_measure(s, b1)) {
                    try {
                        out += an2cn_one(s.substr(a0, a1 - a0), "low") + "到"
                             + an2cn_one(s.substr(t, b1 - t), "low");
                        i = b1;
                        matched = true;
                    } catch (...) {}
                }
            }
            if (!matched) {
                out += s[i];
                ++i;
            }
        }
        s = out;
    }

    // pass 2: date (\d{2,4}年)?(\d{1,2}月)?(\d{1,2}日)? —— 非空匹配才处理；
    //   年（后随'年'）的数字 direct，其余数字 low
    {
        std::string out;
        size_t i = 0;
        while (i < s.size()) {
            size_t p = i;
            std::string match;
            bool any = false;
            {  // 年
                size_t ds, de;
                if (scan_number(s, p, ds, de) && de - ds >= 2 && de - ds <= 4 && cjk_at(s, de, 0x5E74)) {
                    match += s.substr(ds, de - ds);
                    match += "年";
                    p = de + utf8_encode(0x5E74).size();
                    any = true;
                }
            }
            {  // 月
                size_t ds, de;
                if (scan_number(s, p, ds, de) && de - ds <= 2 && cjk_at(s, de, 0x6708)) {
                    match += s.substr(ds, de - ds);
                    match += "月";
                    p = de + utf8_encode(0x6708).size();
                    any = true;
                }
            }
            {  // 日
                size_t ds, de;
                if (scan_number(s, p, ds, de) && de - ds <= 2 && cjk_at(s, de, 0x65E5)) {
                    match += s.substr(ds, de - ds);
                    match += "日";
                    p = de + utf8_encode(0x65E5).size();
                    any = true;
                }
            }
            if (any && !match.empty()) {
                std::string res;
                size_t j = 0;
                while (j < match.size()) {
                    size_t ds, de;
                    if (scan_number(match, j, ds, de)) {
                        std::string num = match.substr(ds, de - ds);
                        bool year = cjk_at(match, de, 0x5E74);
                        try {
                            res += an2cn_one(num, year ? "direct" : "low");
                        } catch (...) {
                            res += num;
                        }
                        j = de;
                    } else {
                        res += match[j];
                        ++j;
                    }
                }
                out += res;
                i = p;
            } else {
                out += s[i];
                ++i;
            }
        }
        s = out;
    }

    // pass 3: fraction \d+/\d+ → low(分母)分之low(分子)
    {
        std::string out;
        size_t i = 0;
        while (i < s.size()) {
            size_t n0, n1;
            if (scan_number(s, i, n0, n1) && n1 < s.size() && s[n1] == '/') {
                size_t d0, d1;
                if (scan_number(s, n1 + 1, d0, d1) && d0 == n1 + 1) {
                    try {
                        out += an2cn_one(s.substr(n1 + 1, d1 - n1 - 1), "low") + "分之"
                             + an2cn_one(s.substr(n0, n1 - n0), "low");
                        i = d1;
                        continue;
                    } catch (...) {}
                }
            }
            out += s[i];
            ++i;
        }
        s = out;
    }

    // pass 4: percent -?(\d+\.)?\d+% → 百分之 + low
    {
        std::string out;
        size_t i = 0;
        while (i < s.size()) {
            size_t st = i;
            if (s[i] == '-') ++i;
            size_t n0, n1;
            if (scan_number(s, i, n0, n1) && n1 < s.size() && s[n1] == '%') {
                try {
                    out += "百分之" + an2cn_one(s.substr(st, n1 - st), "low");
                    i = n1 + 1;
                    continue;
                } catch (...) {}
            }
            out += s[st];
            ++i;
        }
        s = out;
    }

    // pass 5: celsius \d+℃ → low + 摄氏度
    {
        std::string out;
        size_t i = 0;
        const std::string celsius_sym = utf8_encode(0x2103);  // ℃
        while (i < s.size()) {
            size_t n0, n1;
            if (scan_number(s, i, n0, n1) && s.compare(n1, celsius_sym.size(), celsius_sym) == 0) {
                try {
                    out += an2cn_one(s.substr(n0, n1 - n0), "low") + "摄氏度";
                    i = n1 + celsius_sym.size();
                    continue;
                } catch (...) {}
            }
            out += s[i];
            ++i;
        }
        s = out;
    }

    // pass 6: number -?(\d+\.)?\d+ → [负] + low
    {
        std::string out;
        size_t i = 0;
        while (i < s.size()) {
            size_t st = i;
            if (s[i] == '-') ++i;
            size_t n0, n1;
            if (scan_number(s, i, n0, n1)) {
                try {
                    out += an2cn_one(s.substr(st, n1 - st), "low");
                    i = n1;
                    continue;
                } catch (...) {}
            }
            out += s[st];
            ++i;
        }
        s = out;
    }
    return s;
}

// ---------- get_segment 切分 ----------

// `[<[].*?[>\]]|.`：逐字符切分（get_segment 分类用——Python findall 语义）
std::vector<std::string> split_parts(const std::string & text) {
    std::vector<std::string> parts;
    auto cps = utf8_decode(text);
    size_t i = 0;
    while (i < cps.size()) {
        uint32_t c = cps[i];
        if (c == '<' || c == '[') {
            size_t j = i + 1;
            bool found = false;
            for (; j < cps.size(); ++j) {
                if (cps[j] == '>' || cps[j] == ']') { found = true; break; }
            }
            if (found) {
                std::string part;
                for (size_t k = i; k <= j; ++k) part += utf8_encode(cps[k]);
                parts.push_back(part);
                i = j + 1;
                continue;
            }
        }
        parts.push_back(utf8_encode(cps[i]));
        ++i;
    }
    return parts;
}

// `re.split(r"([<[].*?[>\]])", text)`：仅在括号部分切分，非括号文本保持连续块
// （split_segments 用——与 split_parts 的逐字符语义不同）
std::vector<std::string> split_brackets(const std::string & text) {
    std::vector<std::string> parts;
    auto cps = utf8_decode(text);
    size_t i = 0;
    std::string cur;
    while (i < cps.size()) {
        uint32_t c = cps[i];
        if (c == '<' || c == '[') {
            size_t j = i + 1;
            bool found = false;
            for (; j < cps.size(); ++j) {
                if (cps[j] == '>' || cps[j] == ']') { found = true; break; }
            }
            if (found) {
                if (!cur.empty()) { parts.push_back(cur); cur.clear(); }
                std::string bracket;
                for (size_t k = i; k <= j; ++k) bracket += utf8_encode(cps[k]);
                parts.push_back(bracket);
                i = j + 1;
                continue;
            }
        }
        cur += utf8_encode(cps[i]);
        ++i;
    }
    if (!cur.empty()) parts.push_back(cur);
    return parts;
}

// TONE3 校验（Python: x[0:-1].isalpha() and x[-1] in "12345"；TONE3 用 v 表 ü，纯小写字母）
bool valid_tone3(const std::string & x) {
    if (x.size() < 2) return false;
    char last = x.back();
    if (last < '1' || last > '5') return false;
    for (size_t i = 0; i + 1 < x.size(); ++i) {
        char c = x[i];
        if (!(c >= 'a' && c <= 'z')) return false;
    }
    return true;
}

}  // namespace

// ---------- Frontend 成员 ----------

std::vector<std::pair<std::string, std::string>> Frontend::get_segment(const std::string & text) const {
    auto parts = split_parts(text);
    std::vector<std::pair<std::string, std::string>> segs;
    std::string temp_seg;
    std::string temp_lang;
    for (size_t i = 0; i < parts.size(); ++i) {
        const std::string & part = parts[i];
        std::string type;
        auto cps = utf8_decode(part);
        if (part.size() > 1 && part[0] == '<' && part.back() == '>') {
            type = "zh";  // is_pinyin → zh（split_segments 再细分为 pinyin）
        } else if (cps.size() == 1 && is_cjk(cps[0])) {
            type = "zh";
        } else if (cps.size() == 1 && is_ascii_alpha(cps[0])) {
            type = "en";
        } else {
            type = "other";  // [tag] 与其他字符同归 other（split_segments 再细分 tag）
        }
        if (i == 0) {
            temp_seg += part;
            temp_lang = type;
        } else if (temp_lang == "other") {
            temp_seg += part;
            temp_lang = type;
        } else if (type == temp_lang || type == "other") {
            temp_seg += part;
        } else {
            segs.emplace_back(temp_seg, temp_lang);
            temp_seg = part;
            temp_lang = type;
        }
    }
    segs.emplace_back(temp_seg, temp_lang);

    // split_segments：段内再按括号切分（re.split 捕获组语义——非括号文本保持连续），
    // <> → pinyin，[] → tag，其余保持段语言
    std::vector<std::pair<std::string, std::string>> result;
    for (const auto & kv : segs) {
        const std::string & seg = kv.first;
        const std::string & lang = kv.second;
        auto sub = split_brackets(seg);
        for (const std::string & p : sub) {
            if (p.empty()) continue;
            if (p.size() > 1 && p[0] == '<' && p.back() == '>') {
                result.emplace_back(p, "pinyin");
            } else if (p.size() > 1 && p[0] == '[' && p.back() == ']') {
                result.emplace_back(p, "tag");
            } else {
                result.emplace_back(p, lang);
            }
        }
    }
    return result;
}

std::vector<std::string> Frontend::segment_zh_run(const std::string & text) const {
    std::vector<std::string> segs;
    auto cps = utf8_decode(text);
    size_t i = 0;
    while (i < cps.size()) {
        if (!is_han_re_hans(cps[i])) {
            segs.push_back(utf8_encode(cps[i]));
            ++i;
            continue;
        }
        size_t best = 1;
        size_t max_len = std::min(dicts_.max_seg_len, cps.size() - i);
        for (size_t len = max_len; len >= 2; --len) {
            std::string sub;
            for (size_t k = 0; k < len; ++k) sub += utf8_encode(cps[i + k]);
            if (dicts_.seg_dict.count(sub)) {
                best = len;
                break;
            }
        }
        std::string seg;
        for (size_t k = 0; k < best; ++k) seg += utf8_encode(cps[i + k]);
        segs.push_back(seg);
        i += best;
    }
    return segs;
}

std::vector<std::string> Frontend::tokenize_zh(const std::string & text) const {
    std::string normalized = cn2an_an2cn_impl(text);
    auto segs = segment_zh_run(normalized);
    std::vector<std::string> tokens;
    for (const std::string & seg : segs) {
        auto seg_cps = utf8_decode(seg);
        // 非汉字段 → 原样透传（handle_nopinyin 语义；OOV 由映射层跳过）
        bool all_han = !seg_cps.empty();
        for (uint32_t cp : seg_cps) {
            if (!is_han_re_hans(cp)) { all_han = false; break; }
        }
        if (!all_han) {
            for (uint32_t cp : seg_cps) tokens.push_back(utf8_encode(cp));
            continue;
        }
        std::vector<std::string> readings;
        auto it = dicts_.phrases.find(seg);
        if (it != dicts_.phrases.end()) {
            readings = it->second;
        } else {
            // 逐字单字词典；缺字 → 段丢弃（Python 异常会丢整个结果——按段丢弃更稳健，语料无缺字时等价）
            bool ok = true;
            for (uint32_t cp : seg_cps) {
                std::string ch = utf8_encode(cp);
                auto sit = dicts_.singles.find(ch);
                if (sit == dicts_.singles.end()) { ok = false; break; }
                readings.push_back(sit->second);
            }
            if (!ok) continue;
        }
        if (readings.size() != seg_cps.size()) continue;

        // --- 段内变调（_third_tone → _bu → _yi，TONE3 数字直接操作） ---
        auto tone_digit = [](const std::string & syl) { return syl.back(); };
        auto set_tone = [](std::string & syl, char t) { syl.back() = t; };
        {  // _third_tone：连续三声计数；==2 → 首个 3→2；>2 → 除末个外全 3→2
            int third_num = 0;
            for (const auto & r : readings) third_num = (tone_digit(r) == '3') ? third_num + 1 : 0;
            if (third_num == 2) {
                for (auto & r : readings) {
                    if (tone_digit(r) == '3') { set_tone(r, '2'); break; }
                }
            } else if (third_num > 2) {
                int n = 1;
                for (auto & r : readings) {
                    if (tone_digit(r) != '3') continue;
                    if (n == third_num) break;
                    set_tone(r, '2');
                    ++n;
                }
            }
        }
        {  // _bu：不——后随四声 → 二声；否则四声；段末 → 四声
            bool has = false;
            for (uint32_t cp : seg_cps) if (cp == 0x4E0D) { has = true; break; }
            if (has) {
                for (size_t k = 0; k < readings.size(); ++k) {
                    if (seg_cps[k] != 0x4E0D) continue;
                    if (k + 1 < readings.size()) {
                        if (tone_digit(readings[k + 1]) == '4') {
                            if (tone_digit(readings[k]) == '4') set_tone(readings[k], '2');
                        } else {
                            set_tone(readings[k], '4');
                        }
                    } else {
                        set_tone(readings[k], '4');
                    }
                }
            }
        }
        {  // _yi：一——后随四声 → 二声；否则四声；段末 → 一声
            bool has = false;
            for (uint32_t cp : seg_cps) if (cp == 0x4E00) { has = true; break; }
            if (has) {
                for (size_t k = 0; k < readings.size(); ++k) {
                    if (seg_cps[k] != 0x4E00) continue;
                    if (k + 1 < readings.size()) {
                        if (tone_digit(readings[k + 1]) == '4') {
                            if (tone_digit(readings[k]) == '4') set_tone(readings[k], '2');
                        } else {
                            set_tone(readings[k], '4');
                        }
                    } else {
                        set_tone(readings[k], '1');
                    }
                }
            }
        }

        // --- 音节拆分/透传 ---
        for (const std::string & syl : readings) {
            if (valid_tone3(syl)) {
                auto sit = dicts_.syllables.find(syl);
                if (sit != dicts_.syllables.end()) {
                    tokens.insert(tokens.end(), sit->second.begin(), sit->second.end());
                } else {
                    tokens.push_back(syl);  // 兜底（词典音节应全覆盖）
                }
            } else {
                tokens.push_back(syl);  // 非法 TONE3 → 原样透传（标点等）
            }
        }
    }
    return tokens;
}

std::vector<std::string> Frontend::tokenize_en(const std::string & text) const {
    // EnglishTextNormalizer + piper_phonemize（与 Python 黄金输出同源代码库）
    std::string normalized = en::normalize(text);
    auto sentences = en::phonemize_espeak(normalized, "en-us");
    std::vector<std::string> tokens;  // 生产 tokenize_EN：句列表展平（reduce(x+y)）
    for (const auto & sentence : sentences) {
        tokens.insert(tokens.end(), sentence.begin(), sentence.end());
    }
    return tokens;
}

Frontend Frontend::load(const std::string & dir) {
    Frontend fe;
    {
        std::ifstream f(dir + "/phrases.tsv");
        if (!f) throw std::runtime_error("缺 " + dir + "/phrases.tsv");
        std::string line;
        while (std::getline(f, line)) {
            size_t tab = line.find('\t');
            if (tab == std::string::npos) continue;
            std::string phrase = line.substr(0, tab);
            std::vector<std::string> readings;
            std::istringstream ss(line.substr(tab + 1));
            std::string r;
            while (ss >> r) readings.push_back(r);
            fe.dicts_.phrases.emplace(std::move(phrase), std::move(readings));
        }
    }
    {
        std::ifstream f(dir + "/singles.tsv");
        if (!f) throw std::runtime_error("缺 " + dir + "/singles.tsv");
        std::string line;
        while (std::getline(f, line)) {
            size_t tab = line.find('\t');
            if (tab == std::string::npos) continue;
            fe.dicts_.singles.emplace(line.substr(0, tab), line.substr(tab + 1));
        }
    }
    {
        std::ifstream f(dir + "/syllables.tsv");
        if (!f) throw std::runtime_error("缺 " + dir + "/syllables.tsv");
        std::string line;
        while (std::getline(f, line)) {
            size_t tab = line.find('\t');
            if (tab == std::string::npos) continue;
            std::string syl = line.substr(0, tab);
            std::vector<std::string> toks;
            std::istringstream ss(line.substr(tab + 1));
            std::string t;
            while (std::getline(ss, t, ',')) {
                if (!t.empty()) toks.push_back(t);
            }
            fe.dicts_.syllables.emplace(std::move(syl), std::move(toks));
        }
    }
    {
        std::ifstream f(dir + "/tokens.txt");
        if (!f) throw std::runtime_error("缺 " + dir + "/tokens.txt");
        std::string line;
        while (std::getline(f, line)) {
            size_t tab = line.find('\t');
            if (tab == std::string::npos) continue;
            fe.dicts_.token2id.emplace(line.substr(0, tab), std::atoi(line.substr(tab + 1).c_str()));
        }
    }
    // 分词词典 = jieba 词（349k）∪ pypinyin 短语键（47k）——max-match 用
    for (const auto & kv : fe.dicts_.phrases) fe.dicts_.seg_dict.insert(kv.first);
    {
        std::ifstream f(dir + "/jieba_words.txt");
        if (!f) throw std::runtime_error("缺 " + dir + "/jieba_words.txt");
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            fe.dicts_.seg_dict.insert(line);
            fe.dicts_.max_seg_len = std::max(fe.dicts_.max_seg_len, utf8_decode(line).size());
        }
    }
    for (const auto & kv : fe.dicts_.phrases) {
        fe.dicts_.max_seg_len = std::max(fe.dicts_.max_seg_len, utf8_decode(kv.first).size());
    }
    std::fprintf(stderr, "frontend loaded: %zu phrases, %zu singles, %zu syllables, %zu tokens, %zu seg_dict\n",
                 fe.dicts_.phrases.size(), fe.dicts_.singles.size(), fe.dicts_.syllables.size(),
                 fe.dicts_.token2id.size(), fe.dicts_.seg_dict.size());
    return fe;
}

std::vector<std::string> Frontend::text_to_tokens(const std::string & text) const {
    std::string mapped = text;
    // map_punctuations 替换表
    static const std::pair<const char *, const char *> kPunct[] = {
        {"，", ","}, {"。", "."}, {"！", "!"}, {"？", "?"}, {"；", ";"}, {"：", ":"},
        {"、", ","}, {"‘", "'"}, {"“", "\""}, {"”", "\""}, {"’", "'"},
        {"⋯", "…"}, {"···", "…"}, {"・・・", "…"}, {"...", "…"},
    };
    for (const auto & kv : kPunct) {
        mapped = py_replace(mapped, kv.first, kv.second);
    }
    auto segments = get_segment(mapped);
    std::vector<std::string> tokens;
    for (const auto & kv : segments) {
        const std::string & seg = kv.first;
        const std::string & lang = kv.second;
        if (lang == "zh") {
            auto t = tokenize_zh(seg);
            tokens.insert(tokens.end(), t.begin(), t.end());
        } else if (lang == "en") {
            auto t = tokenize_en(seg);
            tokens.insert(tokens.end(), t.begin(), t.end());
        } else if (lang == "pinyin" || lang == "tag") {
            tokens.push_back(seg);  // 原样（含括号）——OOV 由映射层跳过
        }
        // "other" 段跳过（Python texts_to_tokens 不分发 other）
    }
    return tokens;
}

std::vector<int32_t> Frontend::text_to_token_ids(const std::string & text) const {
    auto tokens = text_to_tokens(text);
    std::vector<int32_t> ids;
    for (const std::string & t : tokens) {
        auto it = dicts_.token2id.find(t);
        if (it != dicts_.token2id.end()) {
            ids.push_back(it->second);
        }
        // OOV 跳过（Python logging.debug）
    }
    return ids;
}

std::string Frontend::cn2an_an2cn(const std::string & text) { return cn2an_an2cn_impl(text); }

}  // namespace luxtts