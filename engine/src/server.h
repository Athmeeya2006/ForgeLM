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

#include "model.h"
#include "paged_cache.h"
#include "sampler.h"

namespace flm {

struct Request {
    std::vector<int> prompt;
    int max_new = 64;
    float temperature = 0.0f;  // 0 => greedy
    int top_k = 0;
    uint64_t seed = 1337;
};

class ServeEngine {
public:
    ServeEngine(const Model& model, int tokens_per_block, int n_blocks, int max_batch);
    ~ServeEngine();

    // Submit a request; the future resolves with the generated token ids.
    std::future<std::vector<int>> submit(Request req);
    void shutdown();

    int max_batch() const { return max_batch_; }

private:
    struct Job {
        Request req;
        std::promise<std::vector<int>> promise;
        PagedSequence seq;
        std::vector<int> out;
        int cur = 0;
        std::unique_ptr<Sampler> sampler;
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

// Blocking HTTP server: POST /generate {"prompt": "...", "max_tokens": N}.
// Returns {"text": "..."}. Runs until the process is killed.
int run_http_server(ServeEngine& engine, int port);

}  // namespace flm
