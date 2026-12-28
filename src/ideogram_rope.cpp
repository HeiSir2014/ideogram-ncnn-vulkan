#include "ideogram_rope.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace ideogram {

static constexpr double kRopeTheta = 5000000.0;
static constexpr int kImagePosOffset = 65536;

void build_qwen3_text_rope(int seq_len, ncnn::Mat& cos_out, ncnn::Mat& sin_out)
{
    constexpr int half_dim = 64;
    cos_out.create(half_dim, seq_len);
    sin_out.create(half_dim, seq_len);

    double inv_freq[half_dim];
    for (int k = 0; k < half_dim; ++k)
        inv_freq[k] = 1.0 / std::pow(kRopeTheta, (2.0 * k) / 128.0);

    for (int t = 0; t < seq_len; ++t)
    {
        float* cp = cos_out.row(t);
        float* sp = sin_out.row(t);
        for (int k = 0; k < half_dim; ++k)
        {
            const double ang = double(t) * inv_freq[k];
            cp[k] = float(std::cos(ang));
            sp[k] = float(std::sin(ang));
        }
    }
}

void build_ideogram_mrope(
    int text_len,
    const std::vector<std::pair<int, int>>& ref_grids,
    int gh,
    int gw,
    ncnn::Mat& cos_out,
    ncnn::Mat& sin_out
)
{
    constexpr int half_dim = 128;

    int total_ref = 0;
    for (const auto& g : ref_grids)
        total_ref += g.first * g.second;
    const int total_seq = text_len + total_ref + gh * gw;

    cos_out.create(half_dim, total_seq);
    sin_out.create(half_dim, total_seq);

    double inv_freq[half_dim];
    for (int k = 0; k < half_dim; ++k)
        inv_freq[k] = 1.0 / std::pow(kRopeTheta, (2.0 * k) / 256.0);

    auto write_pos = [&](int row, double pT, double pH, double pW)
    {
        float* cp = cos_out.row(row);
        float* sp = sin_out.row(row);
        for (int k = 0; k < half_dim; ++k)
        {
            double pos = pT;
            if (k < 60)
            {
                const int rem = k % 3;
                if (rem == 1) pos = pH;
                else if (rem == 2) pos = pW;
            }
            const double ang = pos * inv_freq[k];
            cp[k] = float(std::cos(ang));
            sp[k] = float(std::sin(ang));
        }
    };

    int row = 0;
    for (int i = 0; i < text_len; ++i)
        write_pos(row++, double(i), double(i), double(i));

    int start = text_len;
    for (const auto& g : ref_grids)
    {
        const int rh = g.first;
        const int rw = g.second;
        for (int h = 0; h < rh; ++h)
            for (int w = 0; w < rw; ++w)
                write_pos(row++, double(start), double(start + h), double(start + w));
        start += std::max(rh, rw) + 1;
    }

    for (int h = 0; h < gh; ++h)
        for (int w = 0; w < gw; ++w)
            write_pos(row++, double(kImagePosOffset), double(kImagePosOffset + h), double(kImagePosOffset + w));
}

} // namespace ideogram
