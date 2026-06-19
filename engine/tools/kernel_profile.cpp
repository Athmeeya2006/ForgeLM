// Phase 5 profile (perf unavailable on this kernel): time each kernel in
// isolation at the model's real decode sizes (rows=1, matrix-vector), to show
// which op dominates a decode step before we optimize it.
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

#include "matmul.h"
#include "quant.h"

using namespace std;

using clk = chrono::steady_clock;

static vector<float> randv(size_t n, mt19937& g) {
    normal_distribution<float> d(0.f, 0.05f);
    vector<float> v(n);
    for (auto& x : v) x = d(g);
    return v;
}

// time `linear` (rows=1) for in->out, return ns/call
static double time_linear(int in, int out, mt19937& g) {
    auto W = randv((size_t)out * in, g), x = randv(in, g), b = randv(out, g);
    vector<float> y(out);
    int reps = 200000;
    auto t0 = clk::now();
    for (int r = 0; r < reps; ++r) { flm::linear(y.data(), x.data(), W.data(), b.data(), 1, in, out); if (y[0] == 1e30f) reps++; }
    double s = chrono::duration<double>(clk::now() - t0).count();
    return s / reps * 1e9;
}

static double time_q4(int in, int out, mt19937& g) {
    auto W = randv((size_t)out * in, g), x = randv(in, g), b = randv(out, g);
    auto q = flm::quantize_q4(W.data(), out, in, 64);
    vector<float> y(out);
    int reps = 200000;
    auto t0 = clk::now();
    for (int r = 0; r < reps; ++r) { flm::matmul_q4(y.data(), x.data(), q, b.data(), 1); if (y[0] == 1e30f) reps++; }
    double s = chrono::duration<double>(clk::now() - t0).count();
    return s / reps * 1e9;
}

int main() {
    mt19937 g(123);
    const int C = 128, H = 512, V = 256, L = 4;
    struct K { const char* name; int in, out; };
    K ks[] = {
        {"c_attn  C->3C", C, 3 * C}, {"c_proj  C->C", C, C},
        {"mlp_fc  C->H", C, H},      {"mlp_proj H->C", H, C},
        {"lm_head C->V", C, V},
    };
    printf("=== float linear (ns/call, rows=1) ===\n");
    double per_layer = 0, lm = 0;
    for (auto& k : ks) {
        double ns = time_linear(k.in, k.out, g);
        printf("  %-16s %8.1f ns\n", k.name, ns);
        if (string(k.name).rfind("lm_head", 0) == 0) lm = ns; else per_layer += ns;
    }
    double per_token = per_layer * L + lm;
    printf("  -> per-token (x%d layers + lm_head): %.2f us  (=> %.0f tok/s ceiling, matmul only)\n",
                L, per_token / 1000.0, 1e9 / per_token);

    printf("=== int4 matmul_q4 (ns/call, rows=1) ===\n");
    for (auto& k : ks) printf("  %-16s %8.1f ns\n", k.name, time_q4(k.in, k.out, g));
    return 0;
}
