#include "quant.h"

#include <cmath>
#include <stdexcept>
#include <vector>

#include "matmul.h"

using namespace std;

namespace flm {

static constexpr long kThreadMinWork = 1 << 18;  // rows*out*in (match matmul.cpp)

QuantMatrix quantize_q4(const float* W, int out, int in, int group) {
    if (group <= 0 || (group & 1) || in % group != 0)
        throw runtime_error("quantize_q4: bad group size");
    QuantMatrix q;
    q.out = out; q.in = in; q.group = group; q.ngroups = in / group;
    q.scales.resize((size_t)out * q.ngroups);
    q.packed.assign((size_t)out * (in / 2), 0);

    const int inb = in / 2;
    for (int o = 0; o < out; ++o) {
        const float* wr = W + (size_t)o * in;
        uint8_t* pr = q.packed.data() + (size_t)o * inb;
        float* sr = q.scales.data() + (size_t)o * q.ngroups;
        for (int g = 0; g < q.ngroups; ++g) {
            const int base = g * group;
            float maxabs = 0.0f;
            for (int j = 0; j < group; ++j)
                maxabs = max(maxabs, fabs(wr[base + j]));
            float scale = (maxabs > 0.0f) ? (maxabs / 7.0f) : 1.0f;
            sr[g] = scale;
            float inv = 1.0f / scale;
            for (int j = 0; j < group; ++j) {
                int i = base + j;
                int c = (int)lround(wr[i] * inv);
                if (c > 7) c = 7; else if (c < -7) c = -7;  // symmetric int4
                uint8_t nib = (uint8_t)(c + 8);              // 1..15
                size_t b = (size_t)(i / 2);
                if (i & 1) pr[b] = (pr[b] & 0x0F) | (uint8_t)(nib << 4);
                else       pr[b] = (pr[b] & 0xF0) | nib;
            }
        }
    }
    return q;
}

void matmul_q4(float* y, const float* x, const QuantMatrix& q,
               const float* bias, int rows) {
    const int out = q.out, in = q.in, group = q.group, ng = q.ngroups;
    const int inb = in / 2;
    const long work = (long)rows * out * in;
    // Dequantize each output row ONCE into a thread-local buffer, then do an
    // AVX2 dot against every x row (fuses dequant + matmul; threads over `out`).
    #pragma omp parallel if(work >= kThreadMinWork)
    {
        thread_local vector<float> w;
        w.resize(in);
        #pragma omp for schedule(static)
        for (int o = 0; o < out; ++o) {
            const uint8_t* pr = q.packed.data() + (size_t)o * inb;
            const float* sr = q.scales.data() + (size_t)o * ng;
            for (int g = 0; g < ng; ++g) {
                const float scale = sr[g];
                const int base = g * group;
                for (int j = 0; j < group; j += 2) {
                    uint8_t byte = pr[(base + j) / 2];
                    w[base + j]     = (float)((int)(byte & 0x0F) - 8) * scale;
                    w[base + j + 1] = (float)((int)(byte >> 4) - 8) * scale;
                }
            }
            const float bo = bias ? bias[o] : 0.0f;
            for (int r = 0; r < rows; ++r)
                y[(size_t)r * out + o] = bo + dot(x + (size_t)r * in, w.data(), in);
        }
    }
}

void dequant_row(float* dst, const QuantMatrix& q, int row) {
    const int in = q.in, group = q.group, ng = q.ngroups, inb = in / 2;
    const uint8_t* pr = q.packed.data() + (size_t)row * inb;
    const float* sr = q.scales.data() + (size_t)row * ng;
    for (int g = 0; g < ng; ++g) {
        const float scale = sr[g];
        const int base = g * group;
        for (int j = 0; j < group; j += 2) {
            int i = base + j;
            uint8_t byte = pr[i / 2];
            dst[i]     = ((int)(byte & 0x0F) - 8) * scale;
            dst[i + 1] = ((int)(byte >> 4) - 8) * scale;
        }
    }
}

}  // namespace flm
