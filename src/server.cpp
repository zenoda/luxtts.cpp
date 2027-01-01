// luxtts-server: native TTS HTTP service — protocol-compatible with the
// reference luxtts_server.py (wire drop-in replacement).
//
//   GET  /tts_stream?text=  -> int16 PCM 24kHz (whole-response Content-Length;
//                              clients re-chunk for streaming as needed)
//   POST /tts               -> body {"text": ...} -> WAV (1ch/16bit/24kHz)
//   GET  /healthz           -> {"ok":true,"model":"LuxTTS-native","sr":24000,...}
//
// Minimal HTTP/1.1 implementation (no external dependencies): keep-alive loop,
// Content-Length request bodies, percent-decoding ('+' also decodes to space —
// Go url.Values.Encode semantics), idle timeout, SIGPIPE ignored.
// Synthesis is serialized (same lock pattern as the production vocos shared
// state; conversational traffic is naturally serial).
//
// Env: PORT (default 9014) / MODELS_DIR (default ./models) /
//      ESPEAK_DATA (default third_party/piper-phonemize/espeak-ng-data) /
//      THREADS (default 16). Run from the repo root or set the env vars.

#include <arpa/inet.h>
#include <csignal>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "pipeline.h"

namespace {

// ---------- audio helpers ----------

std::vector<int16_t> pcm16(const std::vector<float> & audio) {
    std::vector<int16_t> out(audio.size());
    for (size_t i = 0; i < audio.size(); ++i) {
        float v = std::max(-1.f, std::min(1.f, audio[i]));
        out[i] = static_cast<int16_t>(std::lround(v * 32767.f));
    }
    return out;
}

std::string wav_header(int data_size) {
    std::string h;
    auto u32 = [&h](uint32_t v) { h.append(reinterpret_cast<const char *>(&v), 4); };
    auto u16 = [&h](uint16_t v) { h.append(reinterpret_cast<const char *>(&v), 2); };
    h += "RIFF";
    u32(36 + data_size);
    h += "WAVEfmt ";
    u32(16);
    u16(1);     // PCM
    u16(1);     // mono
    u32(24000);
    u32(24000 * 2);
    u16(2);
    u16(16);
    h += "data";
    u32(data_size);
    return h;
}

// ---------- HTTP helpers ----------

std::string url_decode(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            int v = std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16);
            out += static_cast<char>(v);
            i += 2;
        } else if (s[i] == '+') {
            out += ' ';
        } else {
            out += s[i];
        }
    }
    return out;
}

// Query-string parameter lookup (Go url.Values.Encode semantics: & separated,
// both '+' and %20 decode to space)
std::string query_param(const std::string & query, const std::string & key) {
    size_t pos = 0;
    while (pos < query.size()) {
        size_t amp = query.find('&', pos);
        std::string pair = query.substr(pos, amp == std::string::npos ? std::string::npos : amp - pos);
        size_t eq = pair.find('=');
        if (eq != std::string::npos) {
            std::string k = url_decode(pair.substr(0, eq));
            if (k == key) return url_decode(pair.substr(eq + 1));
        }
        if (amp == std::string::npos) break;
        pos = amp + 1;
    }
    return "";
}

// Extract a JSON string field (flat {"key": "..."} bodies only). Handles
// backslash escapes and \uXXXX including UTF-16 surrogate pairs. Malformed
// input yields "" (never throws — this runs on a detached thread).
std::string json_string_field(const std::string & body, const std::string & key) {
    std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return "";
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return "";
    ++p;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
    if (p >= body.size() || body[p] != '"') return "";
    ++p;
    std::string out;
    try {
        while (p < body.size() && body[p] != '"') {
            if (body[p] == '\\' && p + 1 < body.size()) {
                char e = body[++p];
                switch (e) {
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        if (p + 4 < body.size()) {
                            unsigned cp = std::stoul(body.substr(p + 1, 4), nullptr, 16);
                            p += 4;
                            // UTF-16 surrogate pair: \uD83D\uDE00 -> one code point
                            if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 < body.size() &&
                                body[p] == '\\' && body[p + 1] == 'u') {
                                unsigned lo = std::stoul(body.substr(p + 2, 4), nullptr, 16);
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                    p += 6;
                                }
                            }
                            if (cp < 0x80) out += static_cast<char>(cp);
                            else if (cp < 0x800) {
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
                        }
                        break;
                    }
                    default: out += e;
                }
                ++p;
            } else {
                out += body[p];
                ++p;
            }
        }
    } catch (const std::exception &) {
        return "";
    }
    return out;
}

bool send_all(int fd, const char * data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += size_t(n);
    }
    return true;
}

void send_response(int fd, int status, const char * status_text, const std::string & content_type,
                   const std::string & body, bool keep_alive) {
    std::string head = "HTTP/1.1 " + std::to_string(status) + " " + status_text + "\r\n"
                       + "Content-Type: " + content_type + "\r\n"
                       + "Content-Length: " + std::to_string(body.size()) + "\r\n"
                       + (keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n")
                       + "\r\n";
    if (!send_all(fd, head.data(), head.size())) return;
    if (!body.empty()) send_all(fd, body.data(), body.size());
}

// ---------- request parsing ----------

struct Request {
    std::string method, target, version;
    std::string content_length_str;
    bool close = false;
    bool valid = false;
};

// Read request headers up to \r\n\r\n; false = timeout/closed/oversized
bool read_head(int fd, std::string & buf, size_t & head_end, size_t max_head) {
    char tmp[4096];
    while (true) {
        head_end = buf.find("\r\n\r\n");
        if (head_end != std::string::npos) return true;
        if (buf.size() > max_head) return false;
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, size_t(n));
    }
}

bool read_exact(int fd, std::string & buf, size_t need) {
    char tmp[8192];
    while (buf.size() < need) {
        ssize_t n = ::recv(fd, tmp, std::min(sizeof(tmp), need - buf.size()), 0);
        if (n <= 0) return false;
        buf.append(tmp, size_t(n));
    }
    return true;
}

std::string header_value(const std::string & head_lower, const std::string & key) {
    // head is lowercased; key shape is "content-length: 123\r\n"
    std::string pat = key + ":";
    size_t p = head_lower.find(pat);
    if (p == std::string::npos) return "";
    p += pat.size();
    while (p < head_lower.size() && (head_lower[p] == ' ' || head_lower[p] == '\t')) ++p;
    size_t e = head_lower.find("\r\n", p);
    return head_lower.substr(p, e == std::string::npos ? std::string::npos : e - p);
}

// ---------- connection handling ----------

void handle_connection(int fd, luxtts::Pipeline & pl, std::mutex & gen_lock) {
    // Idle timeout 120s (Go client keep-alive idle connections)
    timeval tv{120, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    std::string buf;
    while (true) {
        buf.clear();
        size_t head_end = 0;
        if (!read_head(fd, buf, head_end, 64 * 1024)) break;  // timeout/closed/oversized

        // Request line
        size_t line_end = buf.find("\r\n");
        std::string line = (line_end == std::string::npos) ? buf : buf.substr(0, line_end);
        Request req;
        {
            size_t sp1 = line.find(' ');
            if (sp1 == std::string::npos) break;
            size_t sp2 = line.find(' ', sp1 + 1);
            req.method = line.substr(0, sp1);
            req.target = (sp2 == std::string::npos) ? line.substr(sp1 + 1) : line.substr(sp1 + 1, sp2 - sp1 - 1);
            req.version = (sp2 == std::string::npos) ? "" : line.substr(sp2 + 1);
        }
        std::string head = buf.substr(0, head_end + 4);
        std::string head_lower = head;
        for (auto & c : head_lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        req.content_length_str = header_value(head_lower, "content-length");
        std::string conn = header_value(head_lower, "connection");
        req.close = (conn == "close") || (req.version == "HTTP/1.0" && conn != "keep-alive");
        req.valid = true;

        // Request body
        std::string body;
        if (!req.content_length_str.empty()) {
            size_t need = 0;
            try {
                need = size_t(std::stoul(req.content_length_str));
            } catch (const std::exception &) {
                send_response(fd, 400, "Bad Request", "text/plain", "", false);
                break;
            }
            if (need > 16u * 1024 * 1024) {  // 16MB cap
                send_response(fd, 413, "Payload Too Large", "text/plain", "", false);
                break;
            }
            // Some bytes may already follow the headers
            std::string rest = buf.substr(head_end + 4);
            if (rest.size() >= need) {
                body = rest.substr(0, need);
            } else if (!read_exact(fd, rest, need - rest.size())) {
                break;
            } else {
                body = rest;
            }
        }

        bool keep_alive = !req.close;
        // ---- routing ----
        size_t q = req.target.find('?');
        std::string path = (q == std::string::npos) ? req.target : req.target.substr(0, q);
        std::string query = (q == std::string::npos) ? "" : req.target.substr(q + 1);

        if (path == "/healthz" && req.method == "GET") {
            send_response(fd, 200, "OK", "application/json",
                          R"({"ok":true,"model":"LuxTTS-native","sr":24000,"backend":"cpp-ort-fp32","vram_mib":0})",
                          keep_alive);
        } else if (path == "/tts_stream" && req.method == "GET") {
            std::string text = query_param(query, "text");
            if (text.empty()) {
                send_response(fd, 400, "Bad Request", "text/plain", "empty text", keep_alive);
            } else {
                try {
                    std::lock_guard<std::mutex> lock(gen_lock);
                    auto t0 = std::chrono::steady_clock::now();
                    auto audio = pl.synthesize(text);
                    auto pcm = pcm16(audio);
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::fprintf(stderr, "[tts_stream] %zu chars -> %.2fs audio in %.2fs\n", text.size(),
                                 pcm.size() / 24000.0, el);
                    std::string body_str(reinterpret_cast<const char *>(pcm.data()), pcm.size() * 2);
                    send_response(fd, 200, "OK", "audio/x-pcm", body_str, keep_alive);
                } catch (const std::invalid_argument & e) {
                    std::fprintf(stderr, "[tts_stream] bad text: %s\n", e.what());
                    send_response(fd, 400, "Bad Request", "text/plain", e.what(), keep_alive);
                } catch (const std::exception & e) {
                    std::fprintf(stderr, "[tts_stream] synthesis error: %s\n", e.what());
                    send_response(fd, 500, "Internal Server Error", "text/plain", "synthesis failed", keep_alive);
                }
            }
        } else if (path == "/tts" && req.method == "POST") {
            std::string text = json_string_field(body, "text");
            if (text.empty()) {
                send_response(fd, 400, "Bad Request", "text/plain", "empty text", keep_alive);
            } else {
                try {
                    std::lock_guard<std::mutex> lock(gen_lock);
                    auto audio = pl.synthesize(text);
                    auto pcm = pcm16(audio);
                    std::string wav = wav_header(int(pcm.size() * 2));
                    wav.append(reinterpret_cast<const char *>(pcm.data()), pcm.size() * 2);
                    std::fprintf(stderr, "[tts] %zu chars -> %.2fs wav\n", text.size(), pcm.size() / 24000.0);
                    send_response(fd, 200, "OK", "audio/wav", wav, keep_alive);
                } catch (const std::invalid_argument & e) {
                    std::fprintf(stderr, "[tts] bad text: %s\n", e.what());
                    send_response(fd, 400, "Bad Request", "text/plain", e.what(), keep_alive);
                } catch (const std::exception & e) {
                    std::fprintf(stderr, "[tts] synthesis error: %s\n", e.what());
                    send_response(fd, 500, "Internal Server Error", "text/plain", "synthesis failed", keep_alive);
                }
            }
        } else {
            send_response(fd, 404, "Not Found", "text/plain", "not found", keep_alive);
        }

        if (!keep_alive) break;
    }
    ::close(fd);
}

std::string env_or(const char * name, const std::string & def) {
    const char * v = std::getenv(name);
    return (v && *v) ? std::string(v) : def;
}

}  // namespace

int main() {
    std::signal(SIGPIPE, SIG_IGN);
    const int port = std::atoi(env_or("PORT", "9014").c_str());
    const std::string models = env_or("MODELS_DIR", "models");
    const std::string espeak = env_or("ESPEAK_DATA", "third_party/piper-phonemize/espeak-ng-data");
    const int threads = std::atoi(env_or("THREADS", "16").c_str());

    try {
        luxtts::Pipeline pl;
        pl.load(models, espeak, threads);
        std::fprintf(stderr, "[luxtts-server] loaded: models=%s threads=%d\n", models.c_str(), threads);

        int srv = ::socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) { perror("socket"); return 1; }
        int one = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
        addr.sin_port = htons(uint16_t(port));
        if (::bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) { perror("bind"); return 1; }
        if (::listen(srv, 16) < 0) { perror("listen"); return 1; }
        std::fprintf(stderr, "[luxtts-server] listening on :%d\n", port);

        std::mutex gen_lock;
        while (true) {
            int fd = ::accept(srv, nullptr, nullptr);
            if (fd < 0) continue;
            std::thread(handle_connection, fd, std::ref(pl), std::ref(gen_lock)).detach();
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[luxtts-server] error: %s\n", e.what());
        std::fprintf(stderr, "(MODELS_DIR=%s ESPEAK_DATA=%s — set them explicitly or run from the repo root; see README)\n",
                     models.c_str(), espeak.c_str());
        return 1;
    }
    return 0;
}