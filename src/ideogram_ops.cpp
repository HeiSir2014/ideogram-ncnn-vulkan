#include "ideogram_ops.h"

#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#include "pipeline.h"
#endif

namespace ideogram {

#if NCNN_VULKAN

static int compile_spirv_cached(const char* src, const ncnn::Option& opt, std::vector<uint32_t>& spirv)
{
    uint32_t flags = 0;
    if (opt.use_fp16_packed) flags |= (1u << 0);
    if (opt.use_fp16_storage) flags |= (1u << 1);
    if (opt.use_fp16_arithmetic) flags |= (1u << 2);
    if (opt.use_bf16_packed) flags |= (1u << 3);
    if (opt.use_bf16_storage) flags |= (1u << 4);
    if (opt.use_cooperative_matrix) flags |= (1u << 5);

    std::string key;
    key.append(reinterpret_cast<const char*>(&flags), sizeof(flags));
    key.append(src);

    static std::mutex s_mu;
    static std::unordered_map<std::string, std::vector<uint32_t>> s_cache;
    {
        std::lock_guard<std::mutex> lk(s_mu);
        auto it = s_cache.find(key);
        if (it != s_cache.end())
        {
            spirv = it->second;
            return 0;
        }
    }
    int ret = ncnn::compile_spirv_module(src, opt, spirv);
    if (ret == 0 && !spirv.empty())
    {
        std::lock_guard<std::mutex> lk(s_mu);
        s_cache.emplace(std::move(key), spirv);
    }
    return ret;
}

static ncnn::Pipeline* make_pipeline(const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt, const char* src, int local_x)
{
    std::vector<uint32_t> spirv;
    if (compile_spirv_cached(src, opt, spirv) != 0)
        return nullptr;
    auto* pipe = new ncnn::Pipeline(vkdev);
    pipe->set_optimal_local_size_xyz(local_x, 1, 1);
    if (pipe->create(spirv.data(), spirv.size() * 4, std::vector<ncnn::vk_specialization_type>()) != 0)
    {
        delete pipe;
        return nullptr;
    }
    return pipe;
}

static const char* k_scale_mod_shader = R"GLSL(
#version 450
layout (binding = 0) readonly buffer x_blob { sfp x_data[]; };
layout (binding = 1) readonly buffer s_blob { sfp s_data[]; };
layout (binding = 2) writeonly buffer y_blob { sfp y_data[]; };
layout (push_constant) uniform parameter { int D; int S; int add_one; } p;
void main()
{
    const int idx = int(gl_GlobalInvocationID.x);
    const int total = p.D * p.S;
    if (idx >= total) return;
    const int c = idx % p.D;
    const float xv = float(buffer_ld1(x_data, idx));
    const float sv = float(buffer_ld1(s_data, c));
    const float factor = (p.add_one != 0) ? (1.0 + sv) : sv;
    buffer_st1(y_data, idx, afp(xv * factor));
}
)GLSL";

static const char* k_tanh_gate_add_shader = R"GLSL(
#version 450
layout (binding = 0) readonly buffer r_blob { sfp r_data[]; };
layout (binding = 1) readonly buffer x_blob { sfp x_data[]; };
layout (binding = 2) readonly buffer g_blob { sfp g_data[]; };
layout (binding = 3) writeonly buffer y_blob { sfp y_data[]; };
layout (push_constant) uniform parameter { int D; int S; } p;
void main()
{
    const int idx = int(gl_GlobalInvocationID.x);
    const int total = p.D * p.S;
    if (idx >= total) return;
    const int c = idx % p.D;
    const float rv = float(buffer_ld1(r_data, idx));
    const float xv = float(buffer_ld1(x_data, idx));
    const float gv = tanh(float(buffer_ld1(g_data, c)));
    buffer_st1(y_data, idx, afp(rv + gv * xv));
}
)GLSL";

static const char* k_swiglu_shader = R"GLSL(
#version 450
layout (binding = 0) readonly buffer g_blob { sfp g_data[]; };
layout (binding = 1) readonly buffer u_blob { sfp u_data[]; };
layout (binding = 2) writeonly buffer y_blob { sfp y_data[]; };
layout (push_constant) uniform parameter { int N; } p;
void main()
{
    const int idx = int(gl_GlobalInvocationID.x);
    if (idx >= p.N) return;
    const float gv = float(buffer_ld1(g_data, idx));
    const float uv = float(buffer_ld1(u_data, idx));
    const float sg = gv / (1.0 + exp(-gv));
    buffer_st1(y_data, idx, afp(sg * uv));
}
)GLSL";

#endif // NCNN_VULKAN

class IdeogramScaleModLayer : public ncnn::Layer
{
public:
    explicit IdeogramScaleModLayer(bool add_one) : add_one_(add_one)
    {
        one_blob_only = false;
        support_vulkan = true;
        support_bf16_storage = true;
        support_fp16_storage = true;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        const ncnn::Mat& x = bottom_blobs[0];
        const ncnn::Mat& s = bottom_blobs[1];
        const int D = x.w;
        const int S = x.h;
        ncnn::Mat& y = top_blobs[0];
        y.create(D, S, 4u, opt.blob_allocator);
        if (y.empty()) return -100;
        const float* sp = s;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int r = 0; r < S; ++r)
        {
            const float* xp = x.row(r);
            float* yp = y.row(r);
            for (int c = 0; c < D; ++c)
                yp[c] = xp[c] * (add_one_ ? (1.0f + sp[c]) : sp[c]);
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        pipe_ = make_pipeline(vkdev, opt, k_scale_mod_shader, 256);
        return pipe_ ? 0 : -1;
    }
    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipe_;
        pipe_ = nullptr;
        return 0;
    }
    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& x = bottom_blobs[0];
        const ncnn::VkMat& s = bottom_blobs[1];
        ncnn::VkMat& y = top_blobs[0];
        y.create_like(x, opt.blob_vkallocator);
        if (y.empty()) return -100;
        std::vector<ncnn::VkMat> b = { x, s, y };
        std::vector<ncnn::vk_constant_type> c(3);
        c[0].i = x.w;
        c[1].i = x.h;
        c[2].i = add_one_ ? 1 : 0;
        ncnn::VkMat disp;
        disp.w = x.w * x.h;
        disp.h = 1;
        disp.c = 1;
        cmd.record_pipeline(pipe_, b, c, disp);
        return 0;
    }
private:
    ncnn::Pipeline* pipe_ = nullptr;
#endif
private:
    bool add_one_ = true;
};

class IdeogramTanhGateAddLayer : public ncnn::Layer
{
public:
    IdeogramTanhGateAddLayer()
    {
        one_blob_only = false;
        support_vulkan = true;
        support_bf16_storage = true;
        support_fp16_storage = true;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        const ncnn::Mat& res = bottom_blobs[0];
        const ncnn::Mat& x = bottom_blobs[1];
        const ncnn::Mat& gate = bottom_blobs[2];
        const int D = res.w;
        const int S = res.h;
        ncnn::Mat& y = top_blobs[0];
        y.create(D, S, 4u, opt.blob_allocator);
        if (y.empty()) return -100;
        const float* gp = gate;
        std::vector<float> tg(D);
        for (int c = 0; c < D; ++c) tg[c] = std::tanh(gp[c]);
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int r = 0; r < S; ++r)
        {
            const float* rp = res.row(r);
            const float* xp = x.row(r);
            float* yp = y.row(r);
            for (int c = 0; c < D; ++c)
                yp[c] = rp[c] + tg[c] * xp[c];
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        pipe_ = make_pipeline(vkdev, opt, k_tanh_gate_add_shader, 256);
        return pipe_ ? 0 : -1;
    }
    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipe_;
        pipe_ = nullptr;
        return 0;
    }
    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& res = bottom_blobs[0];
        const ncnn::VkMat& x = bottom_blobs[1];
        const ncnn::VkMat& gate = bottom_blobs[2];
        ncnn::VkMat& y = top_blobs[0];
        y.create_like(res, opt.blob_vkallocator);
        if (y.empty()) return -100;
        std::vector<ncnn::VkMat> b = { res, x, gate, y };
        std::vector<ncnn::vk_constant_type> c(2);
        c[0].i = res.w;
        c[1].i = res.h;
        ncnn::VkMat disp;
        disp.w = res.w * res.h;
        disp.h = 1;
        disp.c = 1;
        cmd.record_pipeline(pipe_, b, c, disp);
        return 0;
    }
private:
    ncnn::Pipeline* pipe_ = nullptr;
#endif
};

class IdeogramSwiGLULayer : public ncnn::Layer
{
public:
    IdeogramSwiGLULayer()
    {
        one_blob_only = false;
        support_vulkan = true;
        support_bf16_storage = true;
        support_fp16_storage = true;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        const ncnn::Mat& g = bottom_blobs[0];
        const ncnn::Mat& u = bottom_blobs[1];
        ncnn::Mat& y = top_blobs[0];
        y.create_like(g, opt.blob_allocator);
        if (y.empty()) return -100;
        const int n = g.w * g.h;
        const float* gp = g;
        const float* up = u;
        float* yp = y;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < n; ++i)
        {
            const float v = gp[i];
            yp[i] = (v / (1.0f + std::exp(-v))) * up[i];
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        pipe_ = make_pipeline(vkdev, opt, k_swiglu_shader, 256);
        return pipe_ ? 0 : -1;
    }
    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipe_;
        pipe_ = nullptr;
        return 0;
    }
    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& g = bottom_blobs[0];
        const ncnn::VkMat& u = bottom_blobs[1];
        ncnn::VkMat& y = top_blobs[0];
        y.create_like(g, opt.blob_vkallocator);
        if (y.empty()) return -100;
        std::vector<ncnn::VkMat> b = { g, u, y };
        std::vector<ncnn::vk_constant_type> c(1);
        c[0].i = g.w * g.h;
        ncnn::VkMat disp;
        disp.w = g.w * g.h;
        disp.h = 1;
        disp.c = 1;
        cmd.record_pipeline(pipe_, b, c, disp);
        return 0;
    }
private:
    ncnn::Pipeline* pipe_ = nullptr;
#endif
};

static ncnn::Layer* create_scale_mod(void*) { return new IdeogramScaleModLayer(true); }
static ncnn::Layer* create_scale_mul(void*) { return new IdeogramScaleModLayer(false); }
static ncnn::Layer* create_tanh_gate_add(void*) { return new IdeogramTanhGateAddLayer(); }
static ncnn::Layer* create_swiglu(void*) { return new IdeogramSwiGLULayer(); }

void register_ideogram_ops(ncnn::Net& net)
{
    net.register_custom_layer("IdeogramScaleMod", create_scale_mod);
    net.register_custom_layer("IdeogramScaleMul", create_scale_mul);
    net.register_custom_layer("IdeogramTanhGateAdd", create_tanh_gate_add);
    net.register_custom_layer("IdeogramSwiGLU", create_swiglu);
}

} // namespace ideogram
