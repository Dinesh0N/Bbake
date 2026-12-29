#pragma once

#include "bbake/types.hpp"

#include <unordered_map>

namespace bbake {

// SIMD-accelerated RGBA channel packing (ORM, Unity Mask Map, custom presets).
ImageBuffer pack_channels(const std::unordered_map<std::string, const ImageBuffer*>& maps,
                          const ChannelPackSpec& spec,
                          uint32_t width,
                          uint32_t height);

// Post-process tangent-space normal map between OpenGL (+Y) and DirectX (-Y).
void apply_normal_convention(ImageBuffer& normal_ts, NormalConvention conv);

// Generate deterministic high-contrast per-material ID color using golden-ratio HSV spacing.
void material_id_to_rgb(uint32_t mat_id, float out_rgb[3]) noexcept;

} // namespace bbake
