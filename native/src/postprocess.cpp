#include "bbake/postprocess.hpp"
#include "bbake/simd_kernels.hpp"

#include <algorithm>
#include <cmath>

namespace bbake {

void material_id_to_rgb(uint32_t mat_id, float out_rgb[3]) noexcept {
    // Golden-ratio conjugate hue spacing gives maximally distinct deterministic colors.
    constexpr float kGolden = 0.618033988749895f;
    const float h = std::fmod(static_cast<float>(mat_id + 1u) * kGolden, 1.0f);
    const float s = (mat_id % 2u == 0u) ? 0.78f : 0.92f;
    const float v = (mat_id % 3u == 0u) ? 0.95f : ((mat_id % 3u == 1u) ? 0.80f : 0.68f);

    const float c = v * s;
    const float hp = h * 6.0f;
    const float x = c * (1.0f - std::fabs(std::fmod(hp, 2.0f) - 1.0f));
    const float m = v - c;

    float r = 0.0f, g = 0.0f, b = 0.0f;
    if (hp < 1.0f)      { r = c; g = x; b = 0.0f; }
    else if (hp < 2.0f) { r = x; g = c; b = 0.0f; }
    else if (hp < 3.0f) { r = 0.0f; g = c; b = x; }
    else if (hp < 4.0f) { r = 0.0f; g = x; b = c; }
    else if (hp < 5.0f) { r = x; g = 0.0f; b = c; }
    else                { r = c; g = 0.0f; b = x; }

    out_rgb[0] = r + m;
    out_rgb[1] = g + m;
    out_rgb[2] = b + m;
}

void apply_normal_convention(ImageBuffer& normal_ts, NormalConvention conv) {
    if (normal_ts.empty() || conv == NormalConvention::OpenGL) return;
    const std::size_t npix = static_cast<std::size_t>(normal_ts.width) * normal_ts.height;
    simd::flip_normal_y(normal_ts.data.data(), npix);
}

ImageBuffer pack_channels(const std::unordered_map<std::string, const ImageBuffer*>& maps,
                          const ChannelPackSpec& spec,
                          uint32_t width,
                          uint32_t height) {
    ImageBuffer out;
    out.allocate(width, height, 4, 1.0f);
    const std::size_t npix = static_cast<std::size_t>(width) * height;

    auto find_map = [&](const std::string& key) -> const float* {
        if (key.empty() || key == "None") return nullptr;
        auto it = maps.find(key);
        if (it == maps.end() || !it->second || it->second->empty()) return nullptr;
        if (it->second->width != width || it->second->height != height) return nullptr;
        return it->second->data.data();
    };

    const float* src[4] = {
        find_map(spec.r_source),
        find_map(spec.g_source),
        find_map(spec.b_source),
        find_map(spec.a_source),
    };
    const float defs[4] = {spec.default_r, spec.default_g, spec.default_b, spec.default_a};
    const bool  invs[4] = {spec.invert_r, spec.invert_g, spec.invert_b, spec.invert_a};

    float* dst = out.data.data();
    for (std::size_t i = 0; i < npix; ++i) {
        const std::size_t o = i * 4;
        for (int c = 0; c < 4; ++c) {
            float val = src[c] ? src[c][o] : defs[c];
            if (invs[c]) val = 1.0f - val;
            dst[o + c] = std::clamp(val, 0.0f, 1.0f);
        }
    }
    return out;
}

} // namespace bbake
