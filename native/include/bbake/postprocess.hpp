#pragma once

#include "bbake/types.hpp"

#include <unordered_map>
#include <vector>

namespace bbake {

// SIMD-accelerated RGBA channel packing (ORM, Unity Mask Map, Godot, Coat, custom presets).
ImageBuffer pack_channels(const std::unordered_map<std::string, const ImageBuffer*>& maps,
                          const ChannelPackSpec& spec,
                          uint32_t width,
                          uint32_t height);

// Post-process tangent-space normal map between OpenGL (+Y) and DirectX (-Y).
void apply_normal_convention(ImageBuffer& normal_ts, NormalConvention conv);

// SIMD invert RGB channels in place (Roughness <-> Glossiness, Coat Roughness <-> Coat Glossiness).
void invert_image_rgb(ImageBuffer& img);

// SIMD Diffuse * AO multiply (RGB channels modulated by AO.r * strength + (1 - strength)).
void multiply_diffuse_ao(ImageBuffer& diffuse, const ImageBuffer& ao, float strength = 1.0f);

// Box-filter supersampling downsample (factor = 2 or 4).
ImageBuffer downsample_box(const ImageBuffer& src, uint32_t factor);
std::vector<uint8_t> downsample_mask(const std::vector<uint8_t>& mask, uint32_t src_w, uint32_t src_h, uint32_t factor);

// TBB-parallel edge-preserving bilateral denoise operating strictly inside UV coverage mask.
void bilateral_denoise(ImageBuffer& img, const std::vector<uint8_t>& coverage_mask, float strength = 0.5f);

// Generate deterministic high-contrast per-material ID color using golden-ratio HSV spacing.
void material_id_to_rgb(uint32_t mat_id, float out_rgb[3]) noexcept;

} // namespace bbake
