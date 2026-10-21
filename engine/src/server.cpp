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

bool recv_request(int fd, string& body) {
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
    // stash the request line / path detection in body's caller via buf? keep simple: only /generate
    return buf.compare(0, 4, "POST") == 0;
}

// extract a JSON string value for "key": "..."  (handles \" \\ \n \t)
string json_str(const string& s, const string& key) {
    size_t k = s.find("\"" + key + "\"");
    if (k == string::npos) return "";
    size_t q = s.find('"', s.find(':', k) + 1);
    if (q == string::npos) return "";
    string out;
    for (size_t i = q + 1; i < s.size(); ++i) {
        char c = s[i];
        if (c == '\\' && i + 1 < s.size()) {
            char n = s[++i];
            out.push_back(n == 'n' ? '\n' : n == 't' ? '\t' : n);
        } else if (c == '"') break;
        else out.push_back(c);
    }
    return out;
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
    size_t rb = s.find(']', lb);
    if (rb == string::npos) return out;
    size_t i = lb + 1;
    while (i < rb) {
        size_t q = s.find('"', i);
        if (q == string::npos || q > rb) break;
        string val;
        size_t j = q + 1;
        for (; j < s.size(); ++j) {
            char c = s[j];
            if (c == '\\' && j + 1 < s.size()) {
                char n = s[++j];
                val.push_back(n == 'n' ? '\n' : n == 't' ? '\t' : n);
            } else if (c == '"') break;
            else val.push_back(c);
        }
        out.push_back(val);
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
            default: o.push_back(c);
        }
    }
    return o;
}

void handle_conn(int fd, ServeEngine* engine, const BPETokenizer* tok) {
    string body;
    bool ok = recv_request(fd, body);
    string resp;
    if (!ok) {
        resp = "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n";
        ::send(fd, resp.data(), resp.size(), 0);
        ::close(fd);
        return;
    }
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
    string payload = "{\"text\":\"" + json_escape(text) + "\",\"tokens\":" +
                     to_string(r.tokens.size()) + ",\"stop_reason\":\"" +
                     r.stop_reason + "\"}";
    resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
           to_string(payload.size()) + "\r\n\r\n" + payload;
    ::send(fd, resp.data(), resp.size(), 0);
    ::close(fd);
}

}  // namespace

int run_http_server(ServeEngine& engine, const BPETokenizer& tok, int port,
                    const std::string& host) {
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
    printf("ForgeLM server listening on %s:%d  (POST /generate "
           "{\"prompt\":..,\"max_tokens\":N,\"greedy\":true,\"stop\":[..]})\n",
           host.c_str(), port);
    while (true) {
        int cfd = ::accept(srv, nullptr, nullptr);
        if (cfd < 0) continue;
        thread(handle_conn, cfd, &engine, &tok).detach();
    }
    return 0;
}

}  // namespace flm
