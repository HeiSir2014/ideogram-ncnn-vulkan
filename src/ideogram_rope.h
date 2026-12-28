#pragma once

#include "mat.h"
#include <utility>
#include <vector>

namespace ideogram {

/// Build 1D RoPE cos/sin [w=64, h=seq] for Qwen3-VL-8B text encoder (head_dim=128, theta=5e6).
void build_qwen3_text_rope(int seq_len, ncnn::Mat& cos_out, ncnn::Mat& sin_out);

/// Build Ideogram 4.6 3D Interleaved MRoPE cos/sin [w=128, h=total_seq] (head_dim=256, theta=5e6):
/// - Text tokens [0..text_len): (i, i, i)
/// - Ref grids [(rh, rw), ...]: (start, start+h, start+w), start += max(rh, rw) + 1
/// - Target image grid (gh, gw): (65536, 65536+h, 65536+w)
/// - Interleaving: slots 1,4..58 (20 dims) use H; slots 2,5..59 (20 dims) use W; rest (88 dims) use T.
void build_ideogram_mrope(
    int text_len,
    const std::vector<std::pair<int, int>>& ref_grids,
    int gh,
    int gw,
    ncnn::Mat& cos_out,
    ncnn::Mat& sin_out
);

} // namespace ideogram
