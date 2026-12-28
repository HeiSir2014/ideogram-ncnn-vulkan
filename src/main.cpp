#include "ideogram_pipeline.h"
#include "image_io.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#if defined(_WIN32)
#include <windows.h>
#include <shellapi.h>
#endif

static void print_usage()
{
    std::fprintf(stderr,
        "Usage: ideogram-ncnn-vulkan -m <model_dir> -p <prompt> -o <out.png> [options]\n"
        "  -m DIR          ncnn model directory\n"
        "  -p TEXT         prompt\n"
        "  -o PATH         output image (.png / .jpg / .webp)\n"
        "  -i PATH         optional reference image for Image Edit (repeatable)\n"
        "  -s W,H          output size, multiples of 16 (default: 1024,1024)\n"
        "  -l STEPS        denoising steps (default: 12)\n"
        "  --cfg FLOAT     CFG scale (default: 1.0, BasicGuider; >1.0 enables CFG)\n"
        "  -r SEED         random seed (default: 42)\n"
        "  -g GPU          Vulkan GPU index (default: 0, -1 for CPU)\n"
        "  --tiled-vae     use tiled VAE decoding\n"
        "  --snapback      restore unchanged pixels from first -i reference (localized edits)\n");
}

int main(int argc, char** argv)
{
    std::vector<std::string> utf8_args;
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    {
        int wargc = 0;
        LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
        if (wargv && wargc > 0)
        {
            utf8_args.reserve(wargc);
            for (int i = 0; i < wargc; ++i)
            {
                int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
                std::string s(n > 1 ? n - 1 : 0, '\0');
                if (n > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, &s[0], n, nullptr, nullptr);
                utf8_args.push_back(std::move(s));
            }
            LocalFree(wargv);
        }
    }
#endif
    if (utf8_args.empty())
    {
        utf8_args.reserve(argc);
        for (int i = 0; i < argc; ++i) utf8_args.emplace_back(argv[i]);
    }

    std::string model_dir = "models/ideogram-4.6-q8sq";
    std::string out_path = "output.png";
    int gpu_id = 0;
    int threads = 8;
    ideogram::GenerateParams params;

    for (size_t i = 1; i < utf8_args.size(); ++i)
    {
        const std::string& a = utf8_args[i];
        if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else if (a == "-m" && i + 1 < utf8_args.size()) model_dir = utf8_args[++i];
        else if (a == "-p" && i + 1 < utf8_args.size()) params.prompt = utf8_args[++i];
        else if (a == "-o" && i + 1 < utf8_args.size()) out_path = utf8_args[++i];
        else if (a == "-i" && i + 1 < utf8_args.size()) params.ref_image_paths.push_back(utf8_args[++i]);
        else if (a == "-s" && i + 1 < utf8_args.size())
        {
            const std::string& s = utf8_args[++i];
            auto pos = s.find(',');
            if (pos == std::string::npos) pos = s.find('x');
            if (pos != std::string::npos)
            {
                params.width = std::atoi(s.substr(0, pos).c_str());
                params.height = std::atoi(s.substr(pos + 1).c_str());
            }
        }
        else if (a == "-l" && i + 1 < utf8_args.size()) params.steps = std::atoi(utf8_args[++i].c_str());
        else if (a == "--cfg" && i + 1 < utf8_args.size()) params.cfg_scale = float(std::atof(utf8_args[++i].c_str()));
        else if (a == "-r" && i + 1 < utf8_args.size()) params.seed = std::strtoull(utf8_args[++i].c_str(), nullptr, 10);
        else if (a == "-g" && i + 1 < utf8_args.size()) gpu_id = std::atoi(utf8_args[++i].c_str());
        else if (a == "--tiled-vae") params.tiled_vae = true;
        else if (a == "--snapback") params.snapback = true;
    }

    if (params.prompt.empty())
    {
        print_usage();
        return 1;
    }

    ideogram::IdeogramPipeline pipe;
    std::string err;
    if (!pipe.init(model_dir, gpu_id, threads, err))
    {
        std::fprintf(stderr, "[ideogram] init failed: %s\n", err.c_str());
        return 1;
    }

    ncnn::Mat rgb;
    if (!pipe.generate(params, rgb, err))
    {
        std::fprintf(stderr, "[ideogram] generate failed: %s\n", err.c_str());
        return 1;
    }

#if _WIN32
    path_t out_path_os;
    {
        int wlen = MultiByteToWideChar(CP_UTF8, 0, out_path.c_str(), -1, nullptr, 0);
        if (wlen > 1)
        {
            out_path_os.resize(wlen - 1);
            MultiByteToWideChar(CP_UTF8, 0, out_path.c_str(), -1, &out_path_os[0], wlen);
        }
    }
#else
    path_t out_path_os = out_path;
#endif
    if (ImageIO::save_image(out_path_os, rgb, 0, 1) == 0)
    {
        std::fprintf(stderr, "[ideogram] save failed: %s\n", out_path.c_str());
        return 1;
    }

    std::fprintf(stderr, "[ideogram] saved %s (%dx%d)\n", out_path.c_str(), rgb.w, rgb.h);
    return 0;
}
