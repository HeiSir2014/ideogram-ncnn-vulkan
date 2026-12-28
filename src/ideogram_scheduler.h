#pragma once

#include <vector>

namespace ideogram {

/// Ideogram 4.6 Resolution-Shifted Logit-Normal Sigma Schedule.
/// Defaults: steps=12, mu=1.25, std=2.25, alpha=0.25.
/// Returns `steps + 1` descending sigmas ending with 0.0f.
std::vector<float> build_ideogram46_sigmas(
    int steps,
    int width,
    int height,
    double mu = 1.25,
    double std_dev = 2.25,
    double alpha = 0.25
);

/// Ideogram 4.6 per-channel latent normalization remap on top of Flux2 VAE BN latents:
///   process_in  (VAE -> DiT): z_ideo = z_flux2 * scale[c] + shift[c]
///   process_out (DiT -> VAE): z_flux2 = (z_ideo - shift[c]) / scale[c]
void ideogram46_latent_process_in(float* data_hw_x_128, int num_tokens);
void ideogram46_latent_process_out(float* data_hw_x_128, int num_tokens);

} // namespace ideogram
