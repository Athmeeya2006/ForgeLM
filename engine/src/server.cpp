#include "server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <string>

#include "tokenizer.h"

using namespace std;

namespace flm {

ServeEngine::ServeEngine(const Model& model, int tokens_per_block, int n_blocks, int max_batch)
    : model_(model),
      pool_(model.config().n_layer, model.config().n_embd, tokens_per_block, n_blocks),
      max_batch_(max_batch), tpb_(tokens_per_block) {
    worker_ = thread(&ServeEngine::loop, this);
}

ServeEngine::~ServeEngine() { shutdown(); }

int ServeEngine::blocks_needed(int positions) const { return (positions + tpb_ - 1) / tpb_; }

future<GenResult> ServeEngine::submit(Request req) {
    auto job = make_shared<Job>();
    job->req = move(req);
    SamplerConfig sc;
    sc.temperature = job->req.temperature; sc.top_k = job->req.top_k; sc.seed = job->req.seed;
    job->sampler = make_unique<Sampler>(sc);
    auto fut = job->promise.get_future();
    {
        lock_guard<mutex> lk(mu_);
        waiting_.push(job);
    }
    cv_.notify_one();
    return fut;
}

void ServeEngine::shutdown() {
    {
        lock_guard<mutex> lk(mu_);
        if (stop_) return;
        stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

void ServeEngine::loop() {
    const int V = model_.config().vocab_size;
    const int bs = model_.config().block_size;
    while (true) {
        {
            unique_lock<mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !waiting_.empty() || !active_.empty(); });
            // admit waiting requests while batch and block budget allow
            while ((int)active_.size() < max_batch_ && !waiting_.empty()) {
                auto job = waiting_.front();
                int need = blocks_needed((int)job->req.prompt.size() + job->req.max_new);
                if (pool_.free_count() < need) break;  // wait for blocks to free
                waiting_.pop();
                lk.unlock();  // prefill is worker-only work; don't hold the queue lock
                vector<float> lg = model_.paged_prefill(job->req.prompt, job->seq, pool_);
                int first = job->sampler->sample(lg.data(), V);
                if (job->is_stop(first)) {
                    // first generated token is a stop: emit nothing, retire next pass
                    job->done = true;
                    job->stop_reason = "stop";
                } else {
                    job->out.push_back(first);
                    job->cur = first;
                }
                lk.lock();
                active_.push_back(move(job));
            }
        }

        // retire finished sequences, free their blocks
        {
            vector<shared_ptr<Job>> keep;
            keep.reserve(active_.size());
            for (auto& job : active_) {
                if (job->done || (int)job->out.size() >= job->req.max_new ||
                    job->seq.len >= bs) {
                    job->seq.free_all(pool_);
                    GenResult r;
                    r.tokens = move(job->out);
                    r.stop_reason = job->stop_reason;  // "stop" only if a stop token was hit
                    job->promise.set_value(move(r));
                } else {
                    keep.push_back(job);
                }
            }
            active_.swap(keep);
        }

        if (active_.empty()) {
            if (stop_) break;
            continue;
        }

        // one batched decode step across all active sequences (continuous batching)
        vector<PagedSequence*> seqs;
        vector<int> cur;
        seqs.reserve(active_.size());
        cur.reserve(active_.size());
        for (auto& job : active_) { seqs.push_back(&job->seq); cur.push_back(job->cur); }
        vector<float> logits = model_.paged_decode_step(seqs, cur, pool_);
        for (size_t i = 0; i < active_.size(); ++i) {
            int next = active_[i]->sampler->sample(logits.data() + i * V, V);
            if (active_[i]->is_stop(next)) {
                // halt BEFORE emitting the stop token; retire on the next pass
                active_[i]->done = true;
                active_[i]->stop_reason = "stop";
            } else {
                active_[i]->out.push_back(next);
                active_[i]->cur = next;
            }
        }
    }
    // drain on shutdown
    for (auto& job : active_) { job->seq.free_all(pool_); job->promise.set_value({move(job->out), "length"}); }
    lock_guard<mutex> lk(mu_);
    while (!waiting_.empty()) { waiting_.front()->promise.set_value({}); waiting_.pop(); }
}

// ----------------------- minimal HTTP transport -----------------------
namespace {

bool recv_request(int fd, string& body, string& path) {
    string buf;
    char tmp[4096];
    size_t header_end = string::npos;
    // read until headers complete
    while (header_end == string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, n);
        header_end = buf.find("\r\n\r\n");
        if (buf.size() > (1 << 20)) return false;
    }
    size_t clen = 0;
    size_t cpos = buf.find("Content-Length:");
    if (cpos == string::npos) cpos = buf.find("content-length:");
    if (cpos != string::npos) clen = (size_t)strtoul(buf.c_str() + cpos + 15, nullptr, 10);
    size_t body_start = header_end + 4;
    while (buf.size() - body_start < clen) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        buf.append(tmp, n);
    }
    body = buf.substr(body_start, clen);
    size_t sp1 = buf.find(' ');
    size_t sp2 = (sp1 == string::npos) ? string::npos : buf.find(' ', sp1 + 1);
    path = (sp2 == string::npos) ? "/" : buf.substr(sp1 + 1, sp2 - sp1 - 1);
    return buf.compare(0, 4, "POST") == 0;
}

void put_utf8(string& out, uint32_t cp) {
    if (cp < 0x80) out.push_back((char)cp);
    else if (cp < 0x800) { out.push_back((char)(0xC0 | (cp >> 6))); out.push_back((char)(0x80 | (cp & 0x3F))); }
    else if (cp < 0x10000) { out.push_back((char)(0xE0 | (cp >> 12))); out.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); out.push_back((char)(0x80 | (cp & 0x3F))); }
    else { out.push_back((char)(0xF0 | (cp >> 18))); out.push_back((char)(0x80 | ((cp >> 12) & 0x3F))); out.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); out.push_back((char)(0x80 | (cp & 0x3F))); }
}

int hex4(const string& s, size_t i) {   // -1 if not 4 hex digits at s[i..]
    if (i + 4 > s.size()) return -1;
    int v = 0;
    for (size_t k = i; k < i + 4; ++k) {
        char c = s[k];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= c - '0';
        else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
        else return -1;
    }
    return v;
}

// Decode the JSON string whose opening quote is at s[q]; full escape set
// (\" \\ \/ \b \f \n \r \t \uXXXX incl. surrogate pairs). Lone
// surrogates become U+FFFD.
string json_decode_at(const string& s, size_t q) {
    string out;
    for (size_t i = q + 1; i < s.size(); ++i) {
        char c = s[i];
        if (c == '"') break;
        if (c != '\\' || i + 1 >= s.size()) { out.push_back(c); continue; }
        char n = s[++i];
        switch (n) {
            case 'n': out.push_back('\n'); break;
            case 't': out.push_back('\t'); break;
            case 'r': out.push_back('\r'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'u': {
                int v = hex4(s, i + 1);
                if (v < 0) { out.push_back('u'); break; }
                i += 4;
                uint32_t cp = (uint32_t)v;
                if (cp >= 0xD800 && cp <= 0xDBFF && i + 2 < s.size() && s[i + 1] == '\\' && s[i + 2] == 'u') {
                    int lo = hex4(s, i + 3);
                    if (lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + ((uint32_t)lo - 0xDC00);
                        i += 6;
                    } else cp = 0xFFFD;
                } else if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0xFFFD;
                put_utf8(out, cp);
                break;
            }
            default: out.push_back(n);   // \" \\ \/
        }
    }
    return out;
}

// extract a JSON string value for "key": "..."
string json_str(const string& s, const string& key) {
    size_t k = s.find("\"" + key + "\"");
    if (k == string::npos) return "";
    size_t q = s.find('"', s.find(':', k) + 1);
    if (q == string::npos) return "";
    return json_decode_at(s, q);
}

double json_num(const string& s, const string& key, double def) {
    size_t k = s.find("\"" + key + "\"");
    if (k == string::npos) return def;
    size_t c = s.find(':', k);
    if (c == string::npos) return def;
    char* end = nullptr;
    double v = strtod(s.c_str() + c + 1, &end);
    return end == s.c_str() + c + 1 ? def : v;
}

long json_int(const string& s, const string& key, long def) {
    size_t k = s.find("\"" + key + "\"");
    if (k == string::npos) return def;
    size_t c = s.find(':', k);
    if (c == string::npos) return def;
    return strtol(s.c_str() + c + 1, nullptr, 10);
}

// crude boolean: "key": true / false
bool json_bool(const string& s, const string& key, bool def) {
    size_t k = s.find("\"" + key + "\"");
    if (k == string::npos) return def;
    size_t c = s.find(':', k);
    if (c == string::npos) return def;
    size_t t = s.find_first_not_of(" \t\r\n", c + 1);
    if (t == string::npos) return def;
    return s.compare(t, 4, "true") == 0;
}

// extract the string elements of a JSON array value: "key": ["a", "b"]
vector<string> json_str_array(const string& s, const string& key) {
    vector<string> out;
    size_t k = s.find("\"" + key + "\"");
    if (k == string::npos) return out;
    size_t lb = s.find('[', k);
    size_t colon = s.find(':', k);
    if (lb == string::npos || colon == string::npos || lb < colon) return out;
    size_t i = lb + 1;
    while (i < s.size()) {
        size_t q = s.find_first_of("\"]", i);
        if (q == string::npos || s[q] == ']') break;
        out.push_back(json_decode_at(s, q));
        size_t j = q + 1;               // skip to the closing quote
        while (j < s.size() && s[j] != '"') j += (s[j] == '\\') ? 2 : 1;
        i = j + 1;
    }
    return out;
}

string json_escape(const string& s) {
    string o;
    for (char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\t': o += "\\t"; break;
            case '\r': o += "\\r"; break;
            default:
                if ((unsigned char)c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned char)c);
                    o += buf;
                } else o.push_back(c);
        }
    }
    return o;
}

void send_json(int fd, int code, const string& payload) {
    const char* reason = code == 200 ? "OK" : code == 400 ? "Bad Request" :
                         code == 404 ? "Not Found" : "Error";
    string resp = "HTTP/1.1 " + to_string(code) + " " + reason +
                  "\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: " +
                  to_string(payload.size()) + "\r\n\r\n" + payload;
    ::send(fd, resp.data(), resp.size(), 0);
}

string err_json(const string& msg) {
    return "{\"error\":{\"message\":\"" + json_escape(msg) + "\"}}";
}

void handle_generate(int fd, const string& body, ServeEngine* engine, const BPETokenizer* tok) {
    if (!engine) { send_json(fd, 404, err_json("no decoder loaded (start with --weights)")); return; }
    string prompt = json_str(body, "prompt");
    int max_tokens = (int)json_int(body, "max_tokens", 64);
    bool greedy = json_bool(body, "greedy", true);
    vector<string> stops = json_str_array(body, "stop");

    Request req;
    req.prompt = tok->encode_with_specials(prompt);  // recognize <|input|> etc.
    if (req.prompt.empty()) req.prompt.push_back('\n');
    req.max_new = max_tokens;
    req.temperature = greedy ? 0.0f : 0.8f;
    // resolve stop strings to token ids (specials, or single-token encodings)
    for (const string& sstr : stops) {
        int sid = tok->special_id(sstr);
        if (sid < 0) {
            vector<int> enc = tok->encode(sstr);
            if (enc.size() == 1) sid = enc[0];
        }
        if (sid >= 0) req.stop_ids.push_back(sid);
    }

    GenResult r = engine->submit(move(req)).get();
    string text = tok->decode(r.tokens);
    send_json(fd, 200, "{\"text\":\"" + json_escape(text) + "\",\"tokens\":" +
                       to_string(r.tokens.size()) + ",\"stop_reason\":\"" +
                       r.stop_reason + "\"}");
}

// POST /tag {"text": "...", "min_prob": 0.5}
//  -> {"spans":[{"start":s,"end":e,"type":"NAME","score":0.97}], "tokens":n}
// Offsets are unicode code point indices into text (Python str indices).
void handle_tag(int fd, const string& body, const Encoder* enc, const BPETokenizer* tok) {
    if (!enc) { send_json(fd, 404, err_json("no encoder loaded (start with --encoder)")); return; }
    if (body.find("\"text\"") == string::npos) { send_json(fd, 400, err_json("missing text")); return; }
    string text = json_str(body, "text");
    float min_prob = (float)json_num(body, "min_prob", 0.5);
    vector<int> starts, ends;
    vector<int> ids = tok->encode_with_offsets(text, starts, ends);
    vector<float> pr = enc->probs(ids);
    vector<TagSpan> spans = enc->decode(text, pr, starts, ends, min_prob);
    string out = "{\"spans\":[";
    for (size_t i = 0; i < spans.size(); ++i) {
        char sc[32];
        snprintf(sc, sizeof(sc), "%.6f", spans[i].score);
        if (i) out += ",";
        out += "{\"start\":" + to_string(spans[i].start) + ",\"end\":" + to_string(spans[i].end) +
               ",\"type\":\"" + spans[i].type + "\",\"score\":" + sc + "}";
    }
    out += "],\"tokens\":" + to_string(ids.size());
    // "return_probs": true -> per-token label probabilities and BYTE offsets,
    // so a caller can decode at several thresholds from one forward pass
    // (eval/tune_thresholds.py; the Python decode mirrors the engine's)
    if (json_bool(body, "return_probs", false)) {
        const int NL = enc->config().n_labels;
        string ps = ",\"starts\":[", es = ",\"ends\":[", pp = ",\"probs\":[";
        char b[24];
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) { ps += ","; es += ","; pp += ","; }
            ps += to_string(starts[i]);
            es += to_string(ends[i]);
            pp += "[";
            for (int k = 0; k < NL; ++k) {
                snprintf(b, sizeof(b), "%s%.6g", k ? "," : "", pr[i * NL + k]);
                pp += b;
            }
            pp += "]";
        }
        out += ps + "]" + es + "]" + pp + "]";
    }
    out += "}";
    send_json(fd, 200, out);
}

void handle_conn(int fd, ServeEngine* engine, const Encoder* enc, const BPETokenizer* tok) {
    string body, path;
    bool ok = recv_request(fd, body, path);
    if (!ok) {
        send_json(fd, 400, err_json("expected POST"));
    } else if (path.rfind("/tag", 0) == 0) {
        try { handle_tag(fd, body, enc, tok); }
        catch (const exception& e) { send_json(fd, 500, err_json(e.what())); }
    } else {
        // /generate, and any other path for backward compatibility
        try { handle_generate(fd, body, engine, tok); }
        catch (const exception& e) { send_json(fd, 500, err_json(e.what())); }
    }
    ::close(fd);
}

}  // namespace

int run_http_server(ServeEngine* engine, const Encoder* encoder,
                    const BPETokenizer& tok, int port, const std::string& host) {
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { perror("socket"); return 1; }
    int yes = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    // loopback by default: the firewall is the only intended client, and the
    // engine has no auth. Pass --host 0.0.0.0 to expose it deliberately.
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        fprintf(stderr, "bad --host %s\n", host.c_str());
        return 1;
    }
    addr.sin_port = htons((uint16_t)port);
    if (::bind(srv, (sockaddr*)&addr, sizeof(addr)) < 0) { perror("bind"); return 1; }
    if (::listen(srv, 64) < 0) { perror("listen"); return 1; }
    printf("ForgeLM server listening on %s:%d  (POST /generate%s, POST /tag%s)\n",
           host.c_str(), port, engine ? "" : " [off]", encoder ? "" : " [off]");
    while (true) {
        int cfd = ::accept(srv, nullptr, nullptr);
        if (cfd < 0) continue;
        thread(handle_conn, cfd, engine, encoder, &tok).detach();
    }
    return 0;
}

}  // namespace flm
