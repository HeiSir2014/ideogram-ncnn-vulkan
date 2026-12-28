#pragma once

#include "layer.h"
#include "net.h"

namespace ideogram {

/// Register custom Vulkan/CPU layers used by Ideogram 4.6 DiT & Qwen3-VL-8B TE:
/// - `IdeogramScaleMod`:    y[r, c] = x[r, c] * (1.0 + scale[c])
/// - `IdeogramScaleMul`:    y[r, c] = x[r, c] * scale[c]
/// - `IdeogramTanhGateAdd`: y[r, c] = res[r, c] + tanh(gate[c]) * x[r, c]
/// - `IdeogramSwiGLU`:      y[r, c] = silu(gate[r, c]) * up[r, c]
void register_ideogram_ops(ncnn::Net& net);

} // namespace ideogram
