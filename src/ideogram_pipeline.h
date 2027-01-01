#pragma once

#include "bpe_tokenizer.h"
#include "flux2_vae.h"
#include "mat.h"
#include "net.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ideogram {

struct Timings {
    double text_encoder_ms = 0.0;
    double vae_encoder_ms = 0.0;
    double transformer_ms = 0.0;
    double vae_decoder_ms = 0.0;
    double total_ms = 0.0;
};

struct GenerateParams {
    std::string prompt;
    std::vector<std::string> ref_image_paths;
    std::vector<ncnn::Mat> ref_images; // Optional pre-loaded packed RGB u8 images (takes precedence over paths)
    int width = 1024;
    int height = 1024;
    int steps = 12;
    float cfg_scale = 1.0f;
    uint64_t seed = 42;
    bool tiled_vae = false;
    bool snapback = false;
    float snapback_threshold = 15.0f;
    float snapback_blur = 8.0f;
    float snapback_feather = 60.0f;
};

struct TimeModWeights {
    static constexpr int kLayers = 34;
    static constexpr int kHidden = 4608;
    static constexpr int kAdaln = 512;
    static constexpr int kImgIn = 128;
    static constexpr int kRefIn = 512;

    std::vector<float> t_mlp_in_w, t_mlp_in_b;
    std::vector<float> t_mlp_out_w, t_mlp_out_b;
    std::vector<float> adaln_proj_w, adaln_proj_b;
    std::vector<float> final_mod_w, final_mod_b;
    std::vector<float> input_proj_w, input_proj_b;
    std::vector<float> ref_proj_w, ref_proj_b;
    std::vector<float> img_indicator; // [2, 4608]
    std::vector<float> ref_indicator; // [2, 4608]

    std::vector<std::vector<uint16_t>> block_mod_w_f16; // 34 x [18432 * 512]
    std::vector<std::vector<float>> block_mod_b;        // 34 x [18432]

    bool load(const std::string& path, std::string& err);
    void compute_step_mods(float sigma, ncnn::Mat& block_mods_out, ncnn::Mat& final_scale_out) const;
};

/// Pure C++17 Ideogram 4.6 Diff Snapback: restores unchanged pixels from ref_rgb onto edited_rgb
/// using Gaussian-blurred RGB diff thresholding, exact O(W*H) Euclidean distance transform, and smoothstep feathering.
void apply_ideogram46_snapback(
    ncnn::Mat& edited_rgb,
    const ncnn::Mat& ref_rgb,
    float change_threshold = 15.0f,
    float blur_sigma = 8.0f,
    float feather = 60.0f
);

class IdeogramPipeline {
public:
    IdeogramPipeline() = default;
    ~IdeogramPipeline();

    bool init(const std::string& model_dir, int gpu_id, int num_threads, std::string& err);
    bool generate(const GenerateParams& params, ncnn::Mat& rgb_u8_out, std::string& err);
    bool generate(
        const GenerateParams& params,
        ncnn::Mat& rgb_u8_out,
        Timings& timings_out,
        std::string& err,
        const std::function<void(int, int)>& progress_cb = {}
    );

    void unload_all();
    bool is_loaded() const { return te_loaded_ || dit_loaded_; }
    void request_cancel() { cancel_requested_.store(true, std::memory_order_relaxed); }

private:
    bool load_text_encoder(std::string& err);
    void unload_text_encoder();
    bool load_dit(std::string& err);
    void unload_dit();
    bool encode_prompt(const std::string& prompt, bool drop_assistant_tail, ncnn::Mat& text_proj_out, std::string& err);
    bool run_dit_step(
        const ncnn::Mat& text_proj,
        const ncnn::Mat& ref_proj,
        const std::vector<std::pair<int, int>>& ref_grids,
        const ncnn::Mat& img_latents_ideo,
        int gh,
        int gw,
        float sigma,
        const ncnn::Mat& cos_mat,
        const ncnn::Mat& sin_mat,
        ncnn::Mat& vel_out,
        std::string& err
    );

    std::string model_dir_;
    int gpu_id_ = 0;
    int num_threads_ = 8;

    std::unique_ptr<BpeTokenizer> tokenizer_;
    flux3::Flux2Vae vae_;
    TimeModWeights time_mod_;

    ncnn::Net text_encoder_;
    ncnn::Net cond_proj_;
    ncnn::Net dit_blocks_;
    bool te_loaded_ = false;
    bool dit_loaded_ = false;
    std::atomic<bool> cancel_requested_{false};
#if NCNN_VULKAN
    // Job-local DiT scratch allocators, destroyed in unload_dit() so activation/workspace
    // VRAM is released back to the driver when a job ends (never retained in the device pool).
    std::unique_ptr<ncnn::VkBlobAllocator> dit_blob_allocator_;
    std::unique_ptr<ncnn::VkStagingAllocator> dit_staging_allocator_;
#endif
};

} // namespace ideogram
