#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace bbake::simd {

// Returns the active Google Highway dynamic dispatch target name (e.g. AVX3, AVX2, SSE4, NEON, EMU128).
const char* active_target_name() noexcept;

// Vectorized invert: out[i] = 1.0f - in[i] (Roughness <-> Glossiness).
void invert_channel(const float* in_rgba, float* out_rgba, std::size_t num_pixels) noexcept;

// Vectorized OpenGL <-> DirectX normal green-channel flip: g = 1.0f - g.
void flip_normal_y(float* rgba, std::size_t num_pixels) noexcept;

// Vectorized Diffuse * AO multiply (RGB channels multiplied by AO.r).
void multiply_ao(float* diffuse_rgba, const float* ao_rgba, std::size_t num_pixels, float strength) noexcept;

// Vectorized sRGB <-> Linear conversion on RGB channels (preserves alpha).
void linear_to_srgb(float* rgba, std::size_t num_pixels) noexcept;
void srgb_to_linear(float* rgba, std::size_t num_pixels) noexcept;

// Vectorized float [0,1] -> uint8 [0,255] pack for fast PNG/TGA encoding.
void float_to_u8(const float* src, uint8_t* dst, std::size_t count) noexcept;

// Vectorized float [0,1] -> uint16 [0,65535] pack for fast 16-bit PNG encoding.
void float_to_u16(const float* src, uint16_t* dst, std::size_t count) noexcept;

} // namespace bbake::simd
