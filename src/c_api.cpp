// Wire-compatible C ABI implementation for ideogram-ncnn-vulkan (qi_*).

#ifndef IDEOGRAM_C_API_EXPORTS
#define IDEOGRAM_C_API_EXPORTS
#endif
#include "c_api.h"
#include "filesystem_utils.h"
#include "ideogram_pipeline.h"
#include "image_io.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace {

std::mutex g_log_mutex;
qi_log_cb g_log_cb = nullptr;
void* g_log_user_data = nullptr;
std::atomic<uint64_t> g_tmp_seq{0};

std::mutex g_gpu_mutex;
int g_gpu_refcount = 0;

void retain_gpu()
{
    std::lock_guard<std::mutex> lock(g_gpu_mutex);
#if NCNN_VULKAN
    if (g_gpu_refcount == 0)
        ncnn::create_gpu_instance();
#endif
    ++g_gpu_refcount;
}

void release_gpu()
{
    std::lock_guard<std::mutex> lock(g_gpu_mutex);
    if (g_gpu_refcount <= 0)
        return;
    --g_gpu_refcount;
#if NCNN_VULKAN
    if (g_gpu_refcount == 0)
        ncnn::destroy_gpu_instance();
#endif
}

void emit_log(int32_t level, const char* tag, const std::string& msg)
{
    std::lock_guard<std::mutex> lock(g_log_mutex);
    if (g_log_cb)
        g_log_cb(level, tag, msg.c_str(), g_log_user_data);
}

void write_err(char* buf, size_t buf_size, const std::string& msg)
{
    if (!buf || buf_size == 0)
        return;
    std::snprintf(buf, buf_size, "%s", msg.c_str());
}

char* dup_cstr(const std::string& s)
{
    char* out = static_cast<char*>(std::malloc(s.size() + 1));
    if (!out) return nullptr;
    std::memcpy(out, s.c_str(), s.size() + 1);
    return out;
}

path_t utf8_to_os_path(const std::string& s)
{
#if defined(_WIN32)
    path_t out;
    int wlen = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (wlen > 1)
    {
        out.resize(wlen - 1);
        MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &out[0], wlen);
    }
    return out;
#else
    return s;
#endif
}

std::string sanitize_ext(const char* fmt)
{
    if (!fmt || !fmt[0]) return ".png";
    std::string f(fmt);
    for (char& c : f)
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
    if (f == "jpg" || f == "jpeg") return ".jpg";
    if (f == "webp") return ".webp";
    return ".png";
}

std::string sniff_image_ext(const uint8_t* data, size_t size)
{
    if (size >= 8 && data[0] == 0x89 && data[1] == 0x50 && data[2] == 0x4E && data[3] == 0x47)
        return ".png";
    if (size >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF)
        return ".jpg";
    if (size >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0)
        return ".webp";
    return ".png";
}

std::string make_temp_path(const std::string& ext)
{
    const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
#if defined(_WIN32)
    char dir[MAX_PATH] = {};
    DWORD len = GetTempPathA(MAX_PATH, dir);
    std::string base = (len > 0 && len < MAX_PATH) ? std::string(dir) : std::string(".\\");
    return base + "ideogram_tmp_" + std::to_string(_getpid()) + "_" + std::to_string(seq) + ext;
#else
    return "/tmp/ideogram_tmp_" + std::to_string(getpid()) + "_" + std::to_string(seq) + ext;
#endif
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out)
{
    std::ifstream in(utf8_to_os_path(path), std::ios::binary | std::ios::ate);
    if (!in) return false;
    const auto end = in.tellg();
    if (end <= 0) return false;
    out.resize(static_cast<size_t>(end));
    in.seekg(0);
    return static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), end));
}

bool write_file_bytes(const std::string& path, const uint8_t* data, size_t size)
{
    std::ofstream out(utf8_to_os_path(path), std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    return static_cast<bool>(out);
}

bool load_image_from_path(const std::string& path, ncnn::Mat& out)
{
    return ImageIO::load_image(utf8_to_os_path(path), out) == 0 && !out.empty();
}

bool encode_image_to_memory(const ncnn::Mat& rgb, const std::string& ext, std::vector<uint8_t>& out)
{
    const std::string tmp = make_temp_path(ext);
    int ret = ImageIO::save_image(utf8_to_os_path(tmp), rgb, 0, 1);
    bool ok = (ret != 0) && read_file_bytes(tmp, out);
    std::remove(tmp.c_str());
    return ok;
}

bool load_ref_images_from_request(
    const qi_generate_request_t* request,
    std::vector<ncnn::Mat>& out_refs,
    std::string& err
)
{
    if (request->ref_images && request->ref_image_count > 0)
    {
        for (int i = 0; i < request->ref_image_count && out_refs.size() < 10; ++i)
        {
            if (!request->ref_images[i] || !request->ref_images[i][0]) continue;
            ncnn::Mat img;
            if (!load_image_from_path(request->ref_images[i], img))
            {
                err = std::string("failed to load ref_image: ") + request->ref_images[i];
                return false;
            }
            out_refs.push_back(std::move(img));
        }
    }

    if (request->ref_image_buffers && request->ref_image_buffer_count > 0)
    {
        for (int i = 0; i < request->ref_image_buffer_count && out_refs.size() < 10; ++i)
        {
            const auto& bv = request->ref_image_buffers[i];
            if (!bv.data || bv.size == 0) continue;
            const std::string tmp = make_temp_path(sniff_image_ext(bv.data, bv.size));
            ncnn::Mat img;
            bool ok = write_file_bytes(tmp, bv.data, bv.size) && load_image_from_path(tmp, img);
            std::remove(tmp.c_str());
            if (!ok)
            {
                err = "failed to decode ref_image_buffer";
                return false;
            }
            out_refs.push_back(std::move(img));
        }
    }
    return true;
}

} // namespace

struct qi_engine {
    std::mutex mu;
    ideogram::IdeogramPipeline pipe;
};

extern "C" {

QI_API void qi_set_log_callback(qi_log_cb cb, void* user_data)
{
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_log_cb = cb;
    g_log_user_data = user_data;
}

QI_API qi_engine_t* qi_engine_create(const qi_engine_config_t* config, char* err_buf, size_t err_buf_size)
{
    if (!config || !config->model_dir || !config->model_dir[0])
    {
        write_err(err_buf, err_buf_size, "model_dir is required");
        return nullptr;
    }

    retain_gpu();

    auto engine = std::make_unique<qi_engine>();
    const int gpu_id = config->gpu_id;
    const int threads = config->num_threads > 0 ? config->num_threads : 8;

    std::string err;
    if (!engine->pipe.init(config->model_dir, gpu_id, threads, err))
    {
        engine.reset();
        release_gpu();
        write_err(err_buf, err_buf_size, err);
        return nullptr;
    }

    emit_log(QI_LOG_INFO, "ideogram", std::string("initialized Ideogram 4.6 engine from ") + config->model_dir);
    return engine.release();
}

QI_API void qi_engine_destroy(qi_engine_t* engine)
{
    if (!engine) return;
    delete engine;
    release_gpu();
}

QI_API void qi_engine_unload(qi_engine_t* engine)
{
    if (!engine) return;
    std::lock_guard<std::mutex> lock(engine->mu);
    engine->pipe.unload_all();
}

QI_API int32_t qi_engine_is_loaded(qi_engine_t* engine)
{
    if (!engine) return 0;
    std::lock_guard<std::mutex> lock(engine->mu);
    return engine->pipe.is_loaded() ? 1 : 0;
}

QI_API void qi_engine_cancel(qi_engine_t* engine)
{
    if (!engine) return;
    engine->pipe.request_cancel();
}

QI_API int32_t qi_engine_generate(
    qi_engine_t* engine,
    const qi_generate_request_t* request,
    qi_progress_cb progress_cb,
    void* user_data,
    qi_generate_result_t* out_result
)
{
    if (!out_result) return -1;
    std::memset(out_result, 0, sizeof(*out_result));

    if (!engine || !request || !request->prompt)
    {
        out_result->status_code = -1;
        out_result->error_message = dup_cstr("invalid engine or request");
        return -1;
    }

    std::lock_guard<std::mutex> lock(engine->mu);

    ideogram::GenerateParams base_params;
    base_params.prompt = request->prompt;
    base_params.steps = request->steps > 0 ? request->steps : 12;
    base_params.cfg_scale = (request->guidance_scale > 1.001f) ? request->guidance_scale : 1.0f;

    std::string ref_err;
    if (!load_ref_images_from_request(request, base_params.ref_images, ref_err))
    {
        out_result->status_code = -2;
        out_result->error_message = dup_cstr(ref_err);
        return -2;
    }

    // Align dimensions to multiples of 16; default to first ref image size in Edit mode or 1024x1024 in T2I
    int req_w = request->width;
    int req_h = request->height;
    if ((req_w <= 0 || req_h <= 0) && !base_params.ref_images.empty())
    {
        req_w = base_params.ref_images[0].w;
        req_h = base_params.ref_images[0].h;
    }
    if (req_w <= 0) req_w = 1024;
    if (req_h <= 0) req_h = 1024;
    base_params.width = std::max(256, (req_w / 16) * 16);
    base_params.height = std::max(256, (req_h / 16) * 16);
    base_params.tiled_vae = (static_cast<int64_t>(base_params.width) * base_params.height > 1024 * 1024);

    if (const char* env_sb = std::getenv("IDEOGRAM_SNAPBACK"))
    {
        if (std::atoi(env_sb) != 0)
            base_params.snapback = true;
    }

    const int batch = request->batch > 0 ? request->batch : 1;
    const std::string ext = sanitize_ext(request->output_format);
    std::vector<qi_image_item_t> items;
    items.reserve(batch);

    ideogram::Timings acc_timings;
    for (int b = 0; b < batch; ++b)
    {
        ideogram::GenerateParams p = base_params;
        p.seed = request->seed + static_cast<uint64_t>(b);

        ncnn::Mat out_rgb;
        ideogram::Timings t;
        std::string err;
        auto step_t0 = std::chrono::steady_clock::now();
        bool ok = engine->pipe.generate(p, out_rgb, t, err, [&](int step, int total) {
            const auto now = std::chrono::steady_clock::now();
            const double step_ms = std::chrono::duration<double, std::milli>(now - step_t0).count();
            step_t0 = now;
            char sbuf[128];
            std::snprintf(sbuf, sizeof(sbuf), "step %d/%d img=%d/%d ms=%.1f", step, total, b + 1, batch, step_ms);
            emit_log(QI_LOG_INFO, "ideogram", sbuf);
            if (progress_cb)
                progress_cb(b * total + step, batch * total, user_data);
        });

        if (!ok)
        {
            for (auto& it : items) std::free(it.data);
            out_result->status_code = (err == "cancelled") ? 1 : -3;
            out_result->error_message = dup_cstr(err);
            return out_result->status_code;
        }

        std::vector<uint8_t> encoded;
        if (!encode_image_to_memory(out_rgb, ext, encoded))
        {
            for (auto& it : items) std::free(it.data);
            out_result->status_code = -4;
            out_result->error_message = dup_cstr("failed to encode output image");
            return -4;
        }

        qi_image_item_t item{};
        item.data = static_cast<uint8_t*>(std::malloc(encoded.size()));
        if (!item.data)
        {
            for (auto& it : items) std::free(it.data);
            out_result->status_code = -5;
            out_result->error_message = dup_cstr("out of memory");
            return -5;
        }
        std::memcpy(item.data, encoded.data(), encoded.size());
        item.size = encoded.size();
        item.width = out_rgb.w;
        item.height = out_rgb.h;
        item.seed = p.seed;
        items.push_back(item);

        acc_timings.text_encoder_ms += t.text_encoder_ms;
        acc_timings.vae_encoder_ms += t.vae_encoder_ms;
        acc_timings.transformer_ms += t.transformer_ms;
        acc_timings.vae_decoder_ms += t.vae_decoder_ms;
        acc_timings.total_ms += t.total_ms;
    }

    out_result->images = static_cast<qi_image_item_t*>(std::malloc(sizeof(qi_image_item_t) * items.size()));
    std::memcpy(out_result->images, items.data(), sizeof(qi_image_item_t) * items.size());
    out_result->image_count = static_cast<int32_t>(items.size());
    out_result->timings.vision_ms = 0.0;
    out_result->timings.text_encoder_ms = acc_timings.text_encoder_ms;
    out_result->timings.vae_encoder_ms = acc_timings.vae_encoder_ms;
    out_result->timings.transformer_ms = acc_timings.transformer_ms;
    out_result->timings.vae_decoder_ms = acc_timings.vae_decoder_ms;
    out_result->timings.total_ms = acc_timings.total_ms;
    out_result->status_code = 0;
    return 0;
}

QI_API void qi_result_free(qi_generate_result_t* result)
{
    if (!result) return;
    if (result->error_message) std::free(result->error_message);
    if (result->images)
    {
        for (int32_t i = 0; i < result->image_count; ++i)
            std::free(result->images[i].data);
        std::free(result->images);
    }
    std::memset(result, 0, sizeof(*result));
}

QI_API void qi_generate_result_free(qi_generate_result_t* result)
{
    qi_result_free(result);
}

QI_API int32_t qi_engine_encode_condition(
    qi_engine_t* /*engine*/,
    const qi_generate_request_t* /*request*/,
    qi_encode_result_t* out_result
)
{
    if (!out_result) return -1;
    std::memset(out_result, 0, sizeof(*out_result));
    out_result->status_code = -1;
    out_result->error_message = dup_cstr("encode_condition is not implemented for ideogram_c");
    return -1;
}

QI_API void qi_encode_result_free(qi_encode_result_t* result)
{
    if (!result) return;
    if (result->error_message) std::free(result->error_message);
    if (result->condition_data) std::free(result->condition_data);
    if (result->condition_key) std::free(result->condition_key);
    std::memset(result, 0, sizeof(*result));
}

QI_API int32_t qi_engine_has_condition(
    qi_engine_t* /*engine*/,
    const char* /*condition_key*/,
    int32_t /*is_edit*/
)
{
    return 0;
}

} // extern "C"
