// Continuous-batching serve engine + minimal HTTP transport (Phase 7).
// A single worker thread runs batched paged-decode steps over all in-flight
// requests, admitting new ones and retiring finished ones every step
// (continuous batching). The dense matmuls get rows = number of active
// requests, so concurrency turns into wider, better-utilized (and now
// thread-worthy) matmuls. Engine logic is ours; only the socket transport is
// plumbing.
#pragma once
#include <condition_variable>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

#include <string>

#include "encoder.h"
#include "model.h"
#include "paged_cache.h"
#include "sampler.h"
#include "tokenizer.h"

namespace flm {

struct Request {
    std::vector<int> prompt;
    int max_new = 64;
    float temperature = 0.0f;  // 0 => greedy
    int top_k = 0;
    uint64_t seed = 1337;
    std::vector<int> stop_ids;  // generation halts BEFORE emitting any of these
};

// Result of a generation: the produced token ids (never including a stop
// token) and why generation ended.
struct GenResult {
    std::vector<int> tokens;
    std::string stop_reason = "length";  // "stop" | "length"
};

class ServeEngine {
public:
    ServeEngine(const Model& model, int tokens_per_block, int n_blocks, int max_batch);
    ~ServeEngine();

    // Submit a request; the future resolves with the generated tokens and the
    // stop reason.
    std::future<GenResult> submit(Request req);
    void shutdown();

    int max_batch() const { return max_batch_; }

private:
    struct Job {
        Request req;
        std::promise<GenResult> promise;
        PagedSequence seq;
        std::vector<int> out;
        int cur = 0;
        bool done = false;                   // stop token hit this step
        std::string stop_reason = "length";  // set to "stop" when done via stop
        std::unique_ptr<Sampler> sampler;

        bool is_stop(int tok) const {
            for (int s : req.stop_ids) if (s == tok) return true;
            return false;
        }
    };

    void loop();
    int blocks_needed(int positions) const;

    const Model& model_;
    PagedKVPool pool_;
    int max_batch_;
    int tpb_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::queue<std::shared_ptr<Job>> waiting_;
    std::vector<std::shared_ptr<Job>> active_;  // worker-owned
    bool stop_ = false;
    std::thread worker_;
};

// Blocking HTTP server: POST /generate
//   {"prompt": "...", "max_tokens": N, "greedy": true, "stop": ["<|endoftext|>"]}
// Returns {"text": "...", "tokens": N, "stop_reason": "stop"|"length"}.
// The tokenizer resolves stop strings to ids and encodes the prompt WITH
// specials recognized. Runs until the process is killed.
// POST /tag {"text": "...", "min_prob": 0.5} -> {"spans":[{start,end,type,score}]}
// runs the encoder (if loaded). Either engine or encoder may be null.
int run_http_server(ServeEngine* engine, const Encoder* encoder,
                    const BPETokenizer& tok, int port,
                    const std::string& host = "127.0.0.1");

}  // namespace flm
