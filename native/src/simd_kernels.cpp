#include "bbake/config.hpp"
#include "bbake/simd_kernels.hpp"

#include <algorithm>
#include <cmath>

#if BBAKE_HAS_HIGHWAY
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "simd_kernels.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace bbake::simd::HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

void InvertChannelImpl(const float* in_rgba, float* out_rgba, std::size_t num_pixels) {
    const hn::ScalableTag<float> d;
    const std::size_t total = num_pixels * 4;
    const auto one = hn::Set(d, 1.0f);
    std::size_t i = 0;
    const std::size_t lanes = hn::Lanes(d);
    for (; i + lanes <= total; i += lanes) {
        const auto v = hn::LoadU(d, in_rgba + i);
        hn::StoreU(hn::Sub(one, v), d, out_rgba + i);
    }
    for (; i < total; ++i) {
        out_rgba[i] = 1.0f - in_rgba[i];
    }
    // Preserve alpha channel
    for (std::size_t p = 0; p < num_pixels; ++p) {
        out_rgba[p * 4 + 3] = in_rgba[p * 4 + 3];
    }
}

void FlipNormalYImpl(float* rgba, std::size_t num_pixels) {
    for (std::size_t p = 0; p < num_pixels; ++p) {
        rgba[p * 4 + 1] = 1.0f - rgba[p * 4 + 1];
    }
}

void MultiplyAOImpl(float* diffuse_rgba, const float* ao_rgba, std::size_t num_pixels, float strength) {
    const float inv_s = 1.0f - strength;
    for (std::size_t p = 0; p < num_pixels; ++p) {
        const float f = inv_s + strength * ao_rgba[p * 4 + 0];
        diffuse_rgba[p * 4 + 0] *= f;
        diffuse_rgba[p * 4 + 1] *= f;
        diffuse_rgba[p * 4 + 2] *= f;
    }
}

void LinearToSrgbImpl(float* rgba, std::size_t num_pixels) {
    for (std::size_t p = 0; p < num_pixels; ++p) {
        for (int c = 0; c < 3; ++c) {
            float x = std::clamp(rgba[p * 4 + c], 0.0f, 1.0f);
            rgba[p * 4 + c] = (x <= 0.0031308f) ? (x * 12.92f) : (1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f);
        }
    }
}

void SrgbToLinearImpl(float* rgba, std::size_t num_pixels) {
    for (std::size_t p = 0; p < num_pixels; ++p) {
        for (int c = 0; c < 3; ++c) {
            float x = std::clamp(rgba[p * 4 + c], 0.0f, 1.0f);
            rgba[p * 4 + c] = (x <= 0.04045f) ? (x / 12.92f) : std::pow((x + 0.055f) / 1.055f, 2.4f);
        }
    }
}

void FloatToU8Impl(const float* src, uint8_t* dst, std::size_t count) {
    const hn::ScalableTag<float> d;
    const auto zero = hn::Zero(d);
    const auto one = hn::Set(d, 1.0f);
    const auto scale = hn::Set(d, 255.0f);
    const auto half = hn::Set(d, 0.5f);
    std::size_t i = 0;
    const std::size_t lanes = hn::Lanes(d);
    alignas(64) int32_t tmp[64];
    if (lanes <= 64) {
        for (; i + lanes <= count; i += lanes) {
            auto v = hn::Clamp(hn::LoadU(d, src + i), zero, one);
            v = hn::MulAdd(v, scale, half);
            auto iv = hn::ConvertTo(hn::RebindToSigned<decltype(d)>(), v);
            hn::StoreU(iv, hn::RebindToSigned<decltype(d)>(), tmp);
            for (std::size_t k = 0; k < lanes; ++k) {
                dst[i + k] = static_cast<uint8_t>(std::clamp(tmp[k], 0, 255));
            }
        }
    }
    for (; i < count; ++i) {
        dst[i] = static_cast<uint8_t>(std::clamp(src[i], 0.0f, 1.0f) * 255.0f + 0.5f);
    }
}

void FloatToU16Impl(const float* src, uint16_t* dst, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        dst[i] = static_cast<uint16_t>(std::clamp(src[i], 0.0f, 1.0f) * 65535.0f + 0.5f);
    }
}

const char* TargetNameImpl() {
    return hwy::TargetName(HWY_TARGET);
}

} // namespace bbake::simd::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace bbake::simd {

HWY_EXPORT(InvertChannelImpl);
HWY_EXPORT(FlipNormalYImpl);
HWY_EXPORT(MultiplyAOImpl);
HWY_EXPORT(LinearToSrgbImpl);
HWY_EXPORT(SrgbToLinearImpl);
HWY_EXPORT(FloatToU8Impl);
HWY_EXPORT(FloatToU16Impl);
HWY_EXPORT(TargetNameImpl);

const char* active_target_name() noexcept {
    return HWY_DYNAMIC_DISPATCH(TargetNameImpl)();
}
void invert_channel(const float* in_rgba, float* out_rgba, std::size_t num_pixels) noexcept {
    HWY_DYNAMIC_DISPATCH(InvertChannelImpl)(in_rgba, out_rgba, num_pixels);
}
void flip_normal_y(float* rgba, std::size_t num_pixels) noexcept {
    HWY_DYNAMIC_DISPATCH(FlipNormalYImpl)(rgba, num_pixels);
}
void multiply_ao(float* diffuse_rgba, const float* ao_rgba, std::size_t num_pixels, float strength) noexcept {
    HWY_DYNAMIC_DISPATCH(MultiplyAOImpl)(diffuse_rgba, ao_rgba, num_pixels, strength);
}
void linear_to_srgb(float* rgba, std::size_t num_pixels) noexcept {
    HWY_DYNAMIC_DISPATCH(LinearToSrgbImpl)(rgba, num_pixels);
}
void srgb_to_linear(float* rgba, std::size_t num_pixels) noexcept {
    HWY_DYNAMIC_DISPATCH(SrgbToLinearImpl)(rgba, num_pixels);
}
void float_to_u8(const float* src, uint8_t* dst, std::size_t count) noexcept {
    HWY_DYNAMIC_DISPATCH(FloatToU8Impl)(src, dst, count);
}
void float_to_u16(const float* src, uint16_t* dst, std::size_t count) noexcept {
    HWY_DYNAMIC_DISPATCH(FloatToU16Impl)(src, dst, count);
}

} // namespace bbake::simd
#endif // HWY_ONCE

#else // !BBAKE_HAS_HIGHWAY

namespace bbake::simd {

const char* active_target_name() noexcept { return "Scalar+AutoVec"; }

void invert_channel(const float* in_rgba, float* out_rgba, std::size_t num_pixels) noexcept {
    for (std::size_t p = 0; p < num_pixels; ++p) {
        out_rgba[p * 4 + 0] = 1.0f - in_rgba[p * 4 + 0];
        out_rgba[p * 4 + 1] = 1.0f - in_rgba[p * 4 + 1];
        out_rgba[p * 4 + 2] = 1.0f - in_rgba[p * 4 + 2];
        out_rgba[p * 4 + 3] = in_rgba[p * 4 + 3];
    }
}
void flip_normal_y(float* rgba, std::size_t num_pixels) noexcept {
    for (std::size_t p = 0; p < num_pixels; ++p) rgba[p * 4 + 1] = 1.0f - rgba[p * 4 + 1];
}
void multiply_ao(float* diffuse_rgba, const float* ao_rgba, std::size_t num_pixels, float strength) noexcept {
    const float inv_s = 1.0f - strength;
    for (std::size_t p = 0; p < num_pixels; ++p) {
        const float f = inv_s + strength * ao_rgba[p * 4 + 0];
        diffuse_rgba[p * 4 + 0] *= f;
        diffuse_rgba[p * 4 + 1] *= f;
        diffuse_rgba[p * 4 + 2] *= f;
    }
}
void linear_to_srgb(float* rgba, std::size_t num_pixels) noexcept {
    for (std::size_t p = 0; p < num_pixels; ++p) {
        for (int c = 0; c < 3; ++c) {
            float x = std::clamp(rgba[p * 4 + c], 0.0f, 1.0f);
            rgba[p * 4 + c] = (x <= 0.0031308f) ? (x * 12.92f) : (1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f);
        }
    }
}
void srgb_to_linear(float* rgba, std::size_t num_pixels) noexcept {
    for (std::size_t p = 0; p < num_pixels; ++p) {
        for (int c = 0; c < 3; ++c) {
            float x = std::clamp(rgba[p * 4 + c], 0.0f, 1.0f);
            rgba[p * 4 + c] = (x <= 0.04045f) ? (x / 12.92f) : std::pow((x + 0.055f) / 1.055f, 2.4f);
        }
    }
}
void float_to_u8(const float* src, uint8_t* dst, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; ++i)
        dst[i] = static_cast<uint8_t>(std::clamp(src[i], 0.0f, 1.0f) * 255.0f + 0.5f);
}
void float_to_u16(const float* src, uint16_t* dst, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; ++i)
        dst[i] = static_cast<uint16_t>(std::clamp(src[i], 0.0f, 1.0f) * 65535.0f + 0.5f);
}

} // namespace bbake::simd
#endif
