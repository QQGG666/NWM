#pragma once

#include <torch/torch.h>
#include <vector>
#include <cstdint>

struct NWMImpl: torch::nn::Module {
    double wall_value; 
    double d_near;      
    double k;
    double h;
    double beta;

    NWMImpl(double wall_value_=0.243449,
                        double d_near_=0.1,
                        double k_=20.0,
                        double h_=12.0,
                        double beta_=0.5)
        : wall_value(wall_value_), d_near(d_near_),
          k(k_), h(h_), beta(beta_) {}

    torch::Tensor forward(torch::Tensor feat, torch::Tensor sdf) {
        if (sdf.size(2) != feat.size(2) ||
            sdf.size(3) != feat.size(3) ||
            sdf.size(4) != feat.size(4)) {
            sdf = torch::nn::functional::interpolate(
                sdf,
                torch::nn::functional::InterpolateFuncOptions()
                    .size(std::vector<int64_t>{feat.size(2), feat.size(3), feat.size(4)})
                    .mode(torch::kTrilinear)
                    .align_corners(false)
            );
        }

        auto sdf_rel = sdf - wall_value;

        // auto fluid_mask = (sdf_rel > 0).to(feat.dtype());  // Exclude wall points from modulation
        auto fluid_mask = (sdf_rel >= 0).to(feat.dtype());   // Include wall points in modulation

        auto sdf_pos = torch::relu(sdf_rel);

        auto band_gate  = torch::sigmoid(k * (d_near - sdf_pos));
        auto dist_decay = torch::exp(-h * sdf_pos);
        auto near_wall  = band_gate * dist_decay * fluid_mask;

        return feat * (1.0 + beta * near_wall);
    }
};
TORCH_MODULE(NWM);
