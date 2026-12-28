# ideogram-ncnn-vulkan

> **Part of [ncnn-image-studio](https://github.com/HeiSir2014/ncnn-image-studio)** — Zero-Python local AI Image, Video & Speech Studio powered by `ncnn-vulkan` + Rust + Bun.

Pure C++17 / ncnn-vulkan inference engine for **Ideogram 4.6** (Text-to-Image & Multi-Reference Image Edit) with zero Python runtime dependencies.

## Architecture

- **Backbone**: 34-layer single-stream NextDiT / Lumina2-family transformer (`hidden=4608`, `heads=18`, `head_dim=256`, `ffn=12288`, `adaln_dim=512`, `3D interleaved MRoPE`, `Q8_SQ` W8A8-INT8 Tensor Core `16×16×32` Cooperative Matrix, ~8.08 GB resident in 16 GB VRAM with zero paging).
- **Text Encoder**: Qwen3-VL-8B language backbone with 13-layer interleaved hidden-state tap (`layers 0,3,6,9,12,15,18,21,24,27,30,33,35` → `53248-dim` → `llm_cond_norm` + `llm_cond_proj` → `4608-dim`), quantized to `Q4_SQ` (`4.61 GB`).
- **VAE**: AutoencoderKLFlux2 (`32-ch` `/8` latent + `2×2` patchify `128-ch` + `Ideogram46` 128-ch affine normalization), supporting both T2I decoding and multi-reference latent encoding for Image Edit.
- **Scheduler**: FP64 Logit-Normal Resolution-Shifted Flow Matching (`steps=12`, `mu=1.25`, `std=2.25`, `alpha=0.25`, `CFG=1.0` BasicGuider).

## Build

```bash
git submodule update --init --recursive
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target ideogram-ncnn-vulkan
```

## Usage

```bash
# Text-to-Image
ideogram-ncnn-vulkan -m models/ideogram-4.6-q8sq -s 768,1344 -l 12 --cfg 1.0 -r 42 --tiled-vae \
  -p "Your prompt here" -o output.png

# Image Edit (single or multiple -i reference images)
ideogram-ncnn-vulkan -m models/ideogram-4.6-q8sq -s 768,1344 -l 12 --cfg 1.0 -r 42 --tiled-vae \
  -i input.png -p "Describe the desired edit" -o edited.png
```
