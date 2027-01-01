#include "ideogram_pipeline.h"

#include "ideogram_ops.h"
#include "ideogram_rope.h"
#include "ideogram_scheduler.h"
#include "image_io.h"
#include "quant_gemm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>

namespace ideogram {

static inline float fp16_to_f32(uint16_t h)
{
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0)
    {
        if (mant != 0)
        {
            float v = float(mant) * (1.0f / float(1 << 24));
            std::memcpy(&bits, &v, 4);
            bits |= sign;
        }
        else
            bits = sign;
    }
    else if (exp == 31)
    {
        bits = sign | 0x7F800000u | (mant << 13);
    }
    else
    {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.f;
    std::memcpy(&out, &bits, 4);
    return out;
}

static inline float silu_f32(float x)
{
    return x / (1.0f + std::exp(-x));
}

static void linear_f32(const float* x, const float* w, const float* b, float* y, int out_dim, int in_dim)
{
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < out_dim; ++o)
    {
        const float* wr = w + size_t(o) * in_dim;
        double acc = b ? double(b[o]) : 0.0;
        for (int i = 0; i < in_dim; ++i)
            acc += double(x[i]) * double(wr[i]);
        y[o] = float(acc);
    }
}

static void linear_f16w(const float* x, const uint16_t* w, const float* b, float* y, int out_dim, int in_dim)
{
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < out_dim; ++o)
    {
        const uint16_t* wr = w + size_t(o) * in_dim;
        double acc = b ? double(b[o]) : 0.0;
        for (int i = 0; i < in_dim; ++i)
            acc += double(x[i]) * double(fp16_to_f32(wr[i]));
        y[o] = float(acc);
    }
}

bool TimeModWeights::load(const std::string& path, std::string& err)
{
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) { err = "cannot open " + path; return false; }

    char magic[8] = {};
    uint32_t dims[5] = {};
    if (std::fread(magic, 1, 8, fp) != 8 || std::memcmp(magic, "ID46MOD1", 8) != 0 ||
        std::fread(dims, sizeof(uint32_t), 5, fp) != 5)
    {
        std::fclose(fp);
        err = "invalid time_mod.bin header";
        return false;
    }

    auto read_vec_f32 = [&](std::vector<float>& dst, size_t n) -> bool {
        dst.resize(n);
        return std::fread(dst.data(), sizeof(float), n, fp) == n;
    };

    bool ok =
        read_vec_f32(t_mlp_in_w, size_t(kHidden) * kHidden) &&
        read_vec_f32(t_mlp_in_b, kHidden) &&
        read_vec_f32(t_mlp_out_w, size_t(kHidden) * kHidden) &&
        read_vec_f32(t_mlp_out_b, kHidden) &&
        read_vec_f32(adaln_proj_w, size_t(kAdaln) * kHidden) &&
        read_vec_f32(adaln_proj_b, kAdaln) &&
        read_vec_f32(final_mod_w, size_t(kHidden) * kAdaln) &&
        read_vec_f32(final_mod_b, kHidden) &&
        read_vec_f32(input_proj_w, size_t(kHidden) * kImgIn) &&
        read_vec_f32(input_proj_b, kHidden) &&
        read_vec_f32(ref_proj_w, size_t(kHidden) * kRefIn) &&
        read_vec_f32(ref_proj_b, kHidden) &&
        read_vec_f32(img_indicator, size_t(2) * kHidden) &&
        read_vec_f32(ref_indicator, size_t(2) * kHidden);

    block_mod_w_f16.resize(kLayers);
    block_mod_b.resize(kLayers);
    for (int i = 0; ok && i < kLayers; ++i)
    {
        block_mod_w_f16[i].resize(size_t(4) * kHidden * kAdaln);
        block_mod_b[i].resize(size_t(4) * kHidden);
        ok = (std::fread(block_mod_w_f16[i].data(), sizeof(uint16_t), block_mod_w_f16[i].size(), fp) == block_mod_w_f16[i].size()) &&
             (std::fread(block_mod_b[i].data(), sizeof(float), block_mod_b[i].size(), fp) == block_mod_b[i].size());
    }
    std::fclose(fp);
    if (!ok) { err = "truncated time_mod.bin: " + path; return false; }
    return true;
}

void TimeModWeights::compute_step_mods(float sigma, ncnn::Mat& block_mods_out, ncnn::Mat& final_scale_out) const
{
    // Ideogram 4.6 flips sigma: t = 1.0 - sigma
    const double t = 1.0 - double(sigma);
    const double scaled = 1e4 * t;
    constexpr int half = kHidden / 2; // 2304
    std::vector<float> emb(kHidden);
    const double log_max = std::log(10000.0);
    for (int i = 0; i < half; ++i)
    {
        // Critical: denominator is (half - 1) = 2303, sin first then cos!
        const double freq = std::exp(-double(i) * log_max / double(half - 1));
        const double ang = scaled * freq;
        emb[i] = float(std::sin(ang));
        emb[i + half] = float(std::cos(ang));
    }

    std::vector<float> h1(kHidden), t_cond(kHidden), adaln_in(kAdaln), adaln_silu2(kAdaln);
    linear_f32(emb.data(), t_mlp_in_w.data(), t_mlp_in_b.data(), h1.data(), kHidden, kHidden);
    for (float& v : h1) v = silu_f32(v);
    linear_f32(h1.data(), t_mlp_out_w.data(), t_mlp_out_b.data(), t_cond.data(), kHidden, kHidden);

    linear_f32(t_cond.data(), adaln_proj_w.data(), adaln_proj_b.data(), adaln_in.data(), kAdaln, kHidden);
    for (int i = 0; i < kAdaln; ++i)
    {
        adaln_in[i] = silu_f32(adaln_in[i]);
        adaln_silu2[i] = silu_f32(adaln_in[i]); // Double SiLU for final_layer.adaln_modulation!
    }

    block_mods_out.create(kHidden, 4, kLayers);
    for (int i = 0; i < kLayers; ++i)
    {
        float* dst = block_mods_out.channel(i);
        linear_f16w(adaln_in.data(), block_mod_w_f16[i].data(), block_mod_b[i].data(), dst, 4 * kHidden, kAdaln);
    }

    final_scale_out.create(kHidden);
    linear_f32(adaln_silu2.data(), final_mod_w.data(), final_mod_b.data(), (float*)final_scale_out.data, kHidden, kAdaln);
    float* fs = final_scale_out;
    for (int i = 0; i < kHidden; ++i)
        fs[i] += 1.0f;
}

static void configure_net(ncnn::Net& net, int gpu_id, int num_threads)
{
    net.opt.num_threads = num_threads > 0 ? num_threads : 8;
#if NCNN_VULKAN
    if (gpu_id >= 0)
    {
        net.set_vulkan_device(gpu_id);
        net.opt.use_vulkan_compute = true;
        net.opt.use_fp16_packed = false;
        net.opt.use_fp16_storage = false;
        net.opt.use_fp16_arithmetic = false;
        net.opt.use_bf16_packed = true;
        net.opt.use_bf16_storage = true;
        net.opt.use_cooperative_matrix = true;
    }
#endif
    net.opt.lightmode = true;
}

IdeogramPipeline::~IdeogramPipeline()
{
    unload_text_encoder();
    unload_dit();
    vae_.unload_all();
}

bool IdeogramPipeline::init(const std::string& model_dir, int gpu_id, int num_threads, std::string& err)
{
    model_dir_ = model_dir;
    gpu_id_ = gpu_id;
    num_threads_ = num_threads;

    SpecialTokensConfig spec;
    spec.eos_token = "<|endoftext|>";
    spec.pad_token = "<|endoftext|>";
    const std::string vocab = model_dir + "/tokenizer/vocab.txt";
    const std::string merges = model_dir + "/tokenizer/merges.txt";
    {
        std::ifstream f_vocab(vocab);
        std::ifstream f_merges(merges);
        if (!f_vocab.good() || !f_merges.good())
        {
            err = "failed to open tokenizer files: " + vocab + " / " + merges;
            return false;
        }
    }
    {
        auto tok = BpeTokenizer::LoadFromFiles(vocab, merges, spec, false, true, true);
        tok.SetAdditionalSpecialTokens({ "<|endoftext|>", "<|im_start|>", "<|im_end|>" }, false);
        tokenizer_ = std::make_unique<BpeTokenizer>(std::move(tok));
    }

    if (!time_mod_.load(model_dir + "/transformer/time_mod.bin", err))
        return false;
    if (!vae_.load_bn(model_dir + "/vae/vae_bn.bin", err))
        return false;
    qwenimage::register_quant_gemm_layer(text_encoder_);
    register_ideogram_ops(text_encoder_);
    qwenimage::register_quant_gemm_layer(dit_blocks_);
    register_ideogram_ops(dit_blocks_);
    return true;
}

bool IdeogramPipeline::load_text_encoder(std::string& err)
{
    if (te_loaded_) return true;
    configure_net(text_encoder_, gpu_id_, num_threads_);
    const std::string tp = model_dir_ + "/text_encoder/text_encoder.ncnn.param";
    const std::string tb = model_dir_ + "/text_encoder/text_encoder.ncnn.bin";
    if (text_encoder_.load_param(tp.c_str()) != 0 || text_encoder_.load_model(tb.c_str()) != 0)
    {
        text_encoder_.clear();
        err = "failed to load text_encoder from " + tp;
        return false;
    }

    configure_net(cond_proj_, gpu_id_, num_threads_);
    const std::string cp = model_dir_ + "/transformer/cond_proj.ncnn.param";
    const std::string cb = model_dir_ + "/transformer/cond_proj.ncnn.bin";
    if (cond_proj_.load_param(cp.c_str()) != 0 || cond_proj_.load_model(cb.c_str()) != 0)
    {
        err = "failed to load cond_proj from " + cp;
        text_encoder_.clear();
        cond_proj_.clear();
        return false;
    }
    te_loaded_ = true;
    return true;
}

void IdeogramPipeline::unload_text_encoder()
{
    text_encoder_.clear();
    cond_proj_.clear();
    te_loaded_ = false;
}

bool IdeogramPipeline::load_dit(std::string& err)
{
    if (dit_loaded_) return true;
    configure_net(dit_blocks_, gpu_id_, num_threads_);
    const std::string dp = model_dir_ + "/transformer/blocks.ncnn.param";
    const std::string db = model_dir_ + "/transformer/blocks.ncnn.bin";
    if (dit_blocks_.load_param(dp.c_str()) != 0 || dit_blocks_.load_model(db.c_str()) != 0)
    {
        dit_blocks_.clear();
        err = "failed to load DiT blocks from " + dp;
        return false;
    }
    dit_loaded_ = true;
    return true;
}

void IdeogramPipeline::unload_dit()
{
    dit_blocks_.clear();
    dit_loaded_ = false;
#if NCNN_VULKAN
    dit_blob_allocator_.reset();
    dit_staging_allocator_.reset();
#endif
}

bool IdeogramPipeline::encode_prompt(const std::string& prompt, bool drop_assistant_tail, ncnn::Mat& text_proj_out, std::string& err)
{
    if (!load_text_encoder(err)) return false;

    std::string formatted = prompt;
    if (formatted.rfind("<|im_start|>", 0) != 0)
        formatted = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";

    std::vector<int> ids = tokenizer_->encode(formatted, false, false, false, false);
    if (drop_assistant_tail && ids.size() > 3)
        ids.resize(ids.size() - 3);
    const int seq = int(ids.size());
    if (seq <= 0) { err = "empty tokenized prompt"; return false; }

    ncnn::Mat in_ids(seq);
    int* ip = in_ids;
    for (int i = 0; i < seq; ++i) ip[i] = ids[i];

    // Causal attention mask [seq, seq]: 0 for j <= i, -1e9 for j > i
    ncnn::Mat mask(seq, seq);
    for (int i = 0; i < seq; ++i)
    {
        float* mr = mask.row(i);
        for (int j = 0; j < seq; ++j)
            mr[j] = (j <= i) ? 0.0f : -1e9f;
    }

    ncnn::Mat cos_te, sin_te;
    build_qwen3_text_rope(seq, cos_te, sin_te);

#if NCNN_VULKAN
    // Job-local scratch allocators: freed when this function returns instead of being cached
    // in the device's pooled allocators for the lifetime of the engine.
    std::unique_ptr<ncnn::VkBlobAllocator> te_blob_alloc;
    std::unique_ptr<ncnn::VkStagingAllocator> te_staging_alloc;
    if (const ncnn::VulkanDevice* vkdev = text_encoder_.vulkan_device())
    {
        te_blob_alloc.reset(new ncnn::VkBlobAllocator(vkdev));
        te_staging_alloc.reset(new ncnn::VkStagingAllocator(vkdev));
    }
#endif
    ncnn::Mat raw_cond;
    {
        ncnn::Extractor ex = text_encoder_.create_extractor();
#if NCNN_VULKAN
        if (te_blob_alloc && te_staging_alloc)
        {
            ex.set_blob_vkallocator(te_blob_alloc.get());
            ex.set_workspace_vkallocator(te_blob_alloc.get());
            ex.set_staging_vkallocator(te_staging_alloc.get());
        }
#endif
        if (ex.input("in0", in_ids) != 0 || ex.input("in1", mask) != 0 ||
            ex.input("in2", cos_te) != 0 || ex.input("in3", sin_te) != 0 ||
            ex.extract("out0", raw_cond) != 0)
        {
            err = "text_encoder inference failed";
            return false;
        }
    }
    {
        ncnn::Extractor ex = cond_proj_.create_extractor();
#if NCNN_VULKAN
        if (te_blob_alloc && te_staging_alloc)
        {
            ex.set_blob_vkallocator(te_blob_alloc.get());
            ex.set_workspace_vkallocator(te_blob_alloc.get());
            ex.set_staging_vkallocator(te_staging_alloc.get());
        }
#endif
        if (ex.input("in0", raw_cond) != 0 || ex.extract("out0", text_proj_out) != 0)
        {
            err = "cond_proj inference failed";
            return false;
        }
    }
    return true;
}

bool IdeogramPipeline::run_dit_step(
    const ncnn::Mat& text_proj,
    const ncnn::Mat& ref_proj,
    const std::vector<std::pair<int, int>>& /*ref_grids*/,
    const ncnn::Mat& img_latents_ideo,
    int gh,
    int gw,
    float sigma,
    const ncnn::Mat& cos_mat,
    const ncnn::Mat& sin_mat,
    ncnn::Mat& vel_out,
    std::string& err
)
{
    constexpr int D = TimeModWeights::kHidden;
    const int L_text = text_proj.empty() ? 0 : text_proj.h;
    const int L_ref = ref_proj.empty() ? 0 : ref_proj.h;
    const int L_img = gh * gw;
    const int L_cond = L_text + L_ref;
    const int total_seq = L_cond + L_img;

    // 1. Pack [text, ref, input_proj(_img_to_tokens(img))] + indicator embeddings
    ncnn::Mat packed(D, total_seq);
    const float* img_ind0 = time_mod_.img_indicator.data();
    const float* img_ind1 = img_ind0 + D;
    const float* ref_ind0 = time_mod_.ref_indicator.data();
    const float* ref_ind1 = ref_ind0 + D;

    for (int r = 0; r < L_text; ++r)
    {
        const float* src = text_proj.row(r);
        float* dst = packed.row(r);
        for (int c = 0; c < D; ++c)
            dst[c] = src[c] + img_ind0[c] + ref_ind0[c];
    }
    for (int r = 0; r < L_ref; ++r)
    {
        const float* src = ref_proj.row(r);
        float* dst = packed.row(L_text + r);
        for (int c = 0; c < D; ++c)
            dst[c] = src[c] + img_ind0[c] + ref_ind1[c];
    }
    // Reorder each target latent token from Flux2 (c, pi, pj) -> Ideogram (pi, pj, c), project 128 -> 4608, add indicators
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < L_img; ++t)
    {
        const float* src128 = img_latents_ideo.row(t);
        float reordered[128];
        for (int pi = 0; pi < 2; ++pi)
            for (int pj = 0; pj < 2; ++pj)
                for (int c = 0; c < 32; ++c)
                    reordered[(pi * 2 + pj) * 32 + c] = src128[c * 4 + pi * 2 + pj];

        float* dst = packed.row(L_cond + t);
        for (int o = 0; o < D; ++o)
        {
            const float* wr = time_mod_.input_proj_w.data() + size_t(o) * 128;
            float acc = time_mod_.input_proj_b[o] + img_ind1[o] + ref_ind0[o];
            for (int i = 0; i < 128; ++i)
                acc += reordered[i] * wr[i];
            dst[o] = acc;
        }
    }

    ncnn::Mat block_mods, final_scale;
    time_mod_.compute_step_mods(sigma, block_mods, final_scale);

    ncnn::Mat raw_out;
    {
#if NCNN_VULKAN
        const ncnn::VulkanDevice* vkdev = dit_blocks_.vulkan_device();
        if (vkdev && (!dit_blob_allocator_ || !dit_staging_allocator_))
        {
            dit_blob_allocator_.reset(new ncnn::VkBlobAllocator(vkdev));
            dit_staging_allocator_.reset(new ncnn::VkStagingAllocator(vkdev));
        }
        ncnn::VkAllocator* blob_alloc = dit_blob_allocator_.get();
        ncnn::VkAllocator* staging_alloc = dit_staging_allocator_.get();
        bool step_ok = true;
        {
            ncnn::Extractor ex = dit_blocks_.create_extractor();
            if (blob_alloc && staging_alloc)
            {
                ex.set_blob_vkallocator(blob_alloc);
                ex.set_workspace_vkallocator(blob_alloc);
                ex.set_staging_vkallocator(staging_alloc);
            }
            if (ex.input("in0", packed) != 0 || ex.input("in1", cos_mat) != 0 ||
                ex.input("in2", sin_mat) != 0 || ex.input("in3", block_mods) != 0 ||
                ex.input("in4", final_scale) != 0)
            {
                err = "DiT input binding failed";
                step_ok = false;
            }
            // Split 34 DiT layers across periodic Vulkan submits (every 6 layers, zero GPU->CPU copy)
            // so high-res / long-prompt runs stay far below Windows WDDM TDR timeout.
            if (step_ok && vkdev)
            {
                static const char* kCheckpoints[] = { "l05_out", "l11_out", "l17_out", "l23_out", "l29_out" };
                for (const char* ckpt_name : kCheckpoints)
                {
                    ncnn::VkCompute cmd(vkdev);
                    ncnn::VkMat ckpt_gpu;
                    if (ex.extract(ckpt_name, ckpt_gpu, cmd) != 0 || cmd.submit_and_wait() != 0)
                    {
                        err = std::string("DiT forward failed at ") + ckpt_name;
                        step_ok = false;
                        break;
                    }
                }
            }
            if (step_ok && ex.extract("out0", raw_out) != 0)
            {
                err = "DiT forward failed";
                step_ok = false;
            }
        }
        // Extractor (and its VkMats) is destroyed before this scope exits; the job-local
        // scratch allocators are reused across steps and freed in unload_dit().
        if (!step_ok) return false;
#else
        ncnn::Extractor ex = dit_blocks_.create_extractor();
        if (ex.input("in0", packed) != 0 || ex.input("in1", cos_mat) != 0 ||
            ex.input("in2", sin_mat) != 0 || ex.input("in3", block_mods) != 0 ||
            ex.input("in4", final_scale) != 0 || ex.extract("out0", raw_out) != 0)
        {
            err = "DiT forward failed";
            return false;
        }
#endif
    }

    // Slice image tokens [L_cond..total_seq), reorder (pi, pj, c) -> (c, pi, pj), and NEGATE velocity!
    vel_out.create(128, L_img);
    for (int t = 0; t < L_img; ++t)
    {
        const float* src = raw_out.row(L_cond + t);
        float* dst = vel_out.row(t);
        for (int pi = 0; pi < 2; ++pi)
            for (int pj = 0; pj < 2; ++pj)
                for (int c = 0; c < 32; ++c)
                    dst[c * 4 + pi * 2 + pj] = -src[(pi * 2 + pj) * 32 + c];
    }
    return true;
}

// Felzenszwalb & Huttenlocher exact O(N) 1D squared Euclidean distance transform
static void edt_1d(const float* f, float* d, int n, std::vector<int>& v, std::vector<float>& z)
{
    int k = 0;
    v[0] = 0;
    z[0] = -1e20f;
    z[1] = 1e20f;
    for (int q = 1; q < n; ++q)
    {
        float s = ((f[q] + float(q * q)) - (f[v[k]] + float(v[k] * v[k]))) / float(2 * q - 2 * v[k]);
        while (s <= z[k])
        {
            --k;
            s = ((f[q] + float(q * q)) - (f[v[k]] + float(v[k] * v[k]))) / float(2 * q - 2 * v[k]);
        }
        ++k;
        v[k] = q;
        z[k] = s;
        z[k + 1] = 1e20f;
    }
    k = 0;
    for (int q = 0; q < n; ++q)
    {
        while (z[k + 1] < float(q)) ++k;
        const float dq = float(q - v[k]);
        d[q] = dq * dq + f[v[k]];
    }
}

void apply_ideogram46_snapback(
    ncnn::Mat& edited_rgb,
    const ncnn::Mat& ref_rgb,
    float change_threshold,
    float blur_sigma,
    float feather
)
{
    if (edited_rgb.empty() || ref_rgb.empty() || edited_rgb.w != ref_rgb.w || edited_rgb.h != ref_rgb.h)
        return;
    const int W = edited_rgb.w;
    const int H = edited_rgb.h;
    const int N = W * H;
    const unsigned char* ep = (const unsigned char*)edited_rgb.data;
    const unsigned char* rp = (const unsigned char*)ref_rgb.data;

    std::vector<float> diff(N);
    for (int i = 0; i < N; ++i)
    {
        const float dr = std::abs(float(ep[i * 3 + 0]) - float(rp[i * 3 + 0]));
        const float dg = std::abs(float(ep[i * 3 + 1]) - float(rp[i * 3 + 1]));
        const float db = std::abs(float(ep[i * 3 + 2]) - float(rp[i * 3 + 2]));
        diff[i] = (dr + dg + db) * (1.0f / 3.0f);
    }

    if (blur_sigma > 0.0f)
    {
        const int radius = std::max(1, int(std::round(blur_sigma * 4.0f)));
        std::vector<float> kernel(2 * radius + 1);
        float ksum = 0.0f;
        const float inv2s2 = 1.0f / (2.0f * blur_sigma * blur_sigma);
        for (int k = -radius; k <= radius; ++k)
        {
            float w = std::exp(-float(k * k) * inv2s2);
            kernel[k + radius] = w;
            ksum += w;
        }
        for (float& w : kernel) w /= ksum;

        std::vector<float> tmp(N, 0.0f);
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < H; ++y)
        {
            const float* src = diff.data() + size_t(y) * W;
            float* dst = tmp.data() + size_t(y) * W;
            for (int x = 0; x < W; ++x)
            {
                float acc = 0.0f;
                for (int k = -radius; k <= radius; ++k)
                {
                    int sx = x + k;
                    if (sx < 0) sx = -sx;
                    if (sx >= W) sx = 2 * W - 1 - sx;
                    sx = std::clamp(sx, 0, W - 1);
                    acc += src[sx] * kernel[k + radius];
                }
                dst[x] = acc;
            }
        }
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < H; ++y)
        {
            float* dst = diff.data() + size_t(y) * W;
            for (int x = 0; x < W; ++x)
            {
                float acc = 0.0f;
                for (int k = -radius; k <= radius; ++k)
                {
                    int sy = y + k;
                    if (sy < 0) sy = -sy;
                    if (sy >= H) sy = 2 * H - 1 - sy;
                    sy = std::clamp(sy, 0, H - 1);
                    acc += tmp[size_t(sy) * W + x] * kernel[k + radius];
                }
                dst[x] = acc;
            }
        }
    }

    constexpr float kInf = 1e12f;
    bool any_core = false;
    std::vector<float> grid(N, kInf);
    for (int i = 0; i < N; ++i)
    {
        if (diff[i] >= change_threshold)
        {
            grid[i] = 0.0f;
            any_core = true;
        }
    }
    if (!any_core)
    {
        std::memcpy(edited_rgb.data, ref_rgb.data, size_t(N) * 3);
        return;
    }

    // 2D exact EDT: columns then rows
    std::vector<float> dt(N);
    #pragma omp parallel
    {
        std::vector<float> f(std::max(W, H)), d(std::max(W, H)), z(std::max(W, H) + 1);
        std::vector<int> v(std::max(W, H));
        #pragma omp for schedule(static)
        for (int x = 0; x < W; ++x)
        {
            for (int y = 0; y < H; ++y) f[y] = grid[size_t(y) * W + x];
            edt_1d(f.data(), d.data(), H, v, z);
            for (int y = 0; y < H; ++y) dt[size_t(y) * W + x] = d[y];
        }
        #pragma omp for schedule(static)
        for (int y = 0; y < H; ++y)
        {
            const float* row = dt.data() + size_t(y) * W;
            edt_1d(row, d.data(), W, v, z);
            for (int x = 0; x < W; ++x) grid[size_t(y) * W + x] = std::sqrt(std::max(0.0f, d[x]));
        }
    }

    unsigned char* out = (unsigned char*)edited_rgb.data;
    for (int i = 0; i < N; ++i)
    {
        float a = 0.0f;
        if (feather > 0.0f)
        {
            a = std::clamp(1.0f - grid[i] / feather, 0.0f, 1.0f);
            a = a * a * (3.0f - 2.0f * a);
        }
        else
        {
            a = (grid[i] <= 0.0f) ? 1.0f : 0.0f;
        }
        for (int c = 0; c < 3; ++c)
        {
            float v = float(rp[i * 3 + c]) * (1.0f - a) + float(ep[i * 3 + c]) * a;
            out[i * 3 + c] = (unsigned char)std::clamp(int(std::lround(v)), 0, 255);
        }
    }
}

void IdeogramPipeline::unload_all()
{
    unload_text_encoder();
    unload_dit();
    vae_.unload_all();
}

static ncnn::Mat align_rgb_u8_to_16(const ncnn::Mat& rgb)
{
    const int rw16 = (rgb.w / 16) * 16;
    const int rh16 = (rgb.h / 16) * 16;
    const int ch = rgb.elempack;
    if (rw16 == rgb.w && rh16 == rgb.h && ch == 3)
        return rgb;
    ncnn::Mat aligned;
    aligned.create(rw16, rh16, (size_t)3u, 3);
    const unsigned char* sp = (const unsigned char*)rgb.data;
    unsigned char* dp = (unsigned char*)aligned.data;
    for (int y = 0; y < rh16; ++y)
    {
        for (int x = 0; x < rw16; ++x)
        {
            const unsigned char* px = sp + ((size_t)y * rgb.w + x) * ch;
            unsigned char* out = dp + ((size_t)y * rw16 + x) * 3;
            out[0] = px[0];
            out[1] = (ch >= 2) ? px[1] : px[0];
            out[2] = (ch >= 3) ? px[2] : px[0];
        }
    }
    return aligned;
}

bool IdeogramPipeline::generate(const GenerateParams& params, ncnn::Mat& rgb_u8_out, std::string& err)
{
    Timings t;
    return generate(params, rgb_u8_out, t, err, {});
}

bool IdeogramPipeline::generate(
    const GenerateParams& params,
    ncnn::Mat& rgb_u8_out,
    Timings& timings_out,
    std::string& err,
    const std::function<void(int, int)>& progress_cb
)
{
    timings_out = Timings{};
    cancel_requested_.store(false, std::memory_order_relaxed);
    const auto t_total0 = std::chrono::steady_clock::now();

    // Release every resident weight/scratch allocation on all exits (success, failure, cancel)
    // so a failed step can never leave multi-GB nets pinned in VRAM between jobs.
    struct UnloadOnExit
    {
        IdeogramPipeline* self;
        ~UnloadOnExit() { self->unload_all(); }
    } unload_on_exit{ this };

    if (params.width <= 0 || params.height <= 0 || (params.width % 16) != 0 || (params.height % 16) != 0)
    {
        err = "width and height must be positive multiples of 16";
        return false;
    }

    const int gh = params.height / 16;
    const int gw = params.width / 16;
    const int L_img = gh * gw;
    const bool has_refs = !params.ref_images.empty() || !params.ref_image_paths.empty();

    // 1. Encode prompt (+ unload DiT first if loaded, then unload TE before loading DiT to keep 16GB VRAM zero-paging!)
    unload_dit();
    ncnn::Mat text_proj;
    {
        const auto t0 = std::chrono::steady_clock::now();
        if (!encode_prompt(params.prompt, has_refs, text_proj, err))
            return false;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        timings_out.text_encoder_ms = ms;
        std::fprintf(stderr, "[ideogram] text_encoder: %d tokens in %.2f s\n", text_proj.h, ms * 0.001);
        unload_text_encoder();
    }

    if (cancel_requested_.load(std::memory_order_relaxed)) { err = "cancelled"; return false; }

    // 2. Encode reference images for Edit mode (via Flux2 VAE -> Ideogram46 process_in -> 2x2 ref tokens -> ref_latent_proj)
    ncnn::Mat ref_proj;
    ncnn::Mat first_ref_aligned;
    std::vector<std::pair<int, int>> ref_grids;
    if (has_refs)
    {
        const auto tv_enc0 = std::chrono::steady_clock::now();
        std::vector<ncnn::Mat> loaded_refs;
        if (!params.ref_images.empty())
        {
            for (const auto& m : params.ref_images)
                loaded_refs.push_back(align_rgb_u8_to_16(m));
        }
        else
        {
            for (const auto& rpath : params.ref_image_paths)
            {
                ncnn::Mat rgb;
#if _WIN32
                path_t rpath_os;
                {
                    int wlen = MultiByteToWideChar(CP_UTF8, 0, rpath.c_str(), -1, nullptr, 0);
                    if (wlen > 1)
                    {
                        rpath_os.resize(wlen - 1);
                        MultiByteToWideChar(CP_UTF8, 0, rpath.c_str(), -1, &rpath_os[0], wlen);
                    }
                }
#else
                path_t rpath_os = rpath;
#endif
                if (ImageIO::load_image(rpath_os, rgb) != 0 || rgb.empty())
                {
                    err = "failed to load reference image: " + rpath;
                    return false;
                }
                loaded_refs.push_back(align_rgb_u8_to_16(rgb));
            }
        }
        if (!loaded_refs.empty())
            first_ref_aligned = loaded_refs[0];

        if (!vae_.load_encoder(model_dir_, gpu_id_, num_threads_, err))
            return false;
        std::vector<std::vector<float>> all_ref_tokens;
        for (const auto& aligned : loaded_refs)
        {
            ncnn::Mat tok128;
            int lh = 0, lw = 0;
            if (!vae_.encode_to_tokens(aligned, tok128, lh, lw, err))
                return false;
            ideogram46_latent_process_in((float*)tok128.data, lh * lw);

            const int eh = (lh % 2 == 0) ? lh : (lh + 1);
            const int ew = (lw % 2 == 0) ? lw : (lw + 1);
            const int rh = eh / 2;
            const int rw = ew / 2;
            ref_grids.emplace_back(rh, rw);

            for (int ry = 0; ry < rh; ++ry)
            {
                for (int rx = 0; rx < rw; ++rx)
                {
                    std::vector<float> t512(512);
                    for (int rcell = 0; rcell < 2; ++rcell)
                    {
                        const int sy = (ry * 2 + rcell) % lh;
                        for (int ccell = 0; ccell < 2; ++ccell)
                        {
                            const int sx = (rx * 2 + ccell) % lw;
                            const float* src128 = tok128.row(sy * lw + sx);
                            for (int pi = 0; pi < 2; ++pi)
                                for (int pj = 0; pj < 2; ++pj)
                                    for (int c = 0; c < 32; ++c)
                                    {
                                        const int y4 = rcell * 2 + pi;
                                        const int x4 = ccell * 2 + pj;
                                        t512[(y4 * 4 + x4) * 32 + c] = src128[c * 4 + pi * 2 + pj];
                                    }
                        }
                    }
                    all_ref_tokens.push_back(std::move(t512));
                }
            }
        }
        vae_.unload_encoder();

        const int L_ref = int(all_ref_tokens.size());
        ref_proj.create(TimeModWeights::kHidden, L_ref);
        for (int i = 0; i < L_ref; ++i)
            linear_f32(all_ref_tokens[i].data(), time_mod_.ref_proj_w.data(), time_mod_.ref_proj_b.data(),
                       ref_proj.row(i), TimeModWeights::kHidden, 512);
        timings_out.vae_encoder_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv_enc0).count();
        std::fprintf(stderr, "[ideogram] encoded %zu ref image(s) -> %d ref tokens\n", loaded_refs.size(), L_ref);
    }

    if (cancel_requested_.load(std::memory_order_relaxed)) { err = "cancelled"; return false; }

    // 3. Load DiT (8.08 GB Q8_SQ fits 100% resident in 16GB VRAM!)
    if (!load_dit(err)) return false;

    ncnn::Mat cos_cond, sin_cond, cos_uncond, sin_uncond;
    build_ideogram_mrope(text_proj.h, ref_grids, gh, gw, cos_cond, sin_cond);
    const bool use_cfg = params.cfg_scale > 1.001f;
    if (use_cfg)
        build_ideogram_mrope(0, ref_grids, gh, gw, cos_uncond, sin_uncond);

    const std::vector<float> sigmas = build_ideogram46_sigmas(params.steps, params.width, params.height);
    ncnn::Mat empty_text;

    ncnn::Mat x(128, L_img);
    {
        std::mt19937_64 rng(params.seed);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        float* xp = x;
        const float s0_init = sigmas[0];
        for (int i = 0; i < 128 * L_img; ++i)
            xp[i] = dist(rng) * s0_init;
    }

    // 4. Euler Flow Denoising Loop
    const auto t_dit0 = std::chrono::steady_clock::now();
    for (int step = 0; step < params.steps; ++step)
    {
        if (cancel_requested_.load(std::memory_order_relaxed))
        {
            unload_dit();
            err = "cancelled";
            return false;
        }
        const auto ts0 = std::chrono::steady_clock::now();
        const float s0 = sigmas[step];
        const float s1 = sigmas[step + 1];
        const float dt = s1 - s0;

        ncnn::Mat v_cond, v_uncond;
        if (!run_dit_step(text_proj, ref_proj, ref_grids, x, gh, gw, s0, cos_cond, sin_cond, v_cond, err))
            return false;

        float* xp = x;
        const float* vc = v_cond;
        if (use_cfg)
        {
            if (!run_dit_step(empty_text, ref_proj, ref_grids, x, gh, gw, s0, cos_uncond, sin_uncond, v_uncond, err))
                return false;
            const float* vu = v_uncond;
            for (int i = 0; i < 128 * L_img; ++i)
                xp[i] += dt * (vu[i] + params.cfg_scale * (vc[i] - vu[i]));
        }
        else
        {
            for (int i = 0; i < 128 * L_img; ++i)
                xp[i] += dt * vc[i];
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
        std::fprintf(stderr, "[ideogram] step %d/%d (sigma=%.4f->%.4f) %.2f s\n", step + 1, params.steps, s0, s1, sec);
        if (progress_cb)
            progress_cb(step + 1, params.steps);
    }
    timings_out.transformer_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dit0).count();

    unload_dit();

    // 5. Remap Ideogram46 latent -> Flux2 BN latent & decode via Flux2 VAE
    ideogram46_latent_process_out((float*)x.data, L_img);
    if (!vae_.load_decoder(model_dir_, gpu_id_, num_threads_, err))
        return false;
    const auto tv0 = std::chrono::steady_clock::now();
    if (!vae_.decode_from_tokens(x, gh, gw, rgb_u8_out, params.tiled_vae, err))
        return false;
    timings_out.vae_decoder_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
    std::fprintf(stderr, "[ideogram] vae decode: %.2f s\n", timings_out.vae_decoder_ms * 0.001);
    vae_.unload_decoder();

    // 6. Optional pure-C++17 Diff Snapback for localized Image Edit pixel preservation
    if (params.snapback && !first_ref_aligned.empty() &&
        rgb_u8_out.w == first_ref_aligned.w && rgb_u8_out.h == first_ref_aligned.h)
    {
        apply_ideogram46_snapback(rgb_u8_out, first_ref_aligned, params.snapback_threshold, params.snapback_blur, params.snapback_feather);
    }

    timings_out.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();
    return true;
}

} // namespace ideogram
