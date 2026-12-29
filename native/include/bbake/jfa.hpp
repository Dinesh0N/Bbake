#pragma once

#include "bbake/types.hpp"

#include <cstdint>
#include <vector>

namespace bbake {

// Jump Flooding Algorithm (JFA) UV island margin dilation/bleeding.
// Runs in O(log(padding_px)) parallel passes instead of O(padding_px) serial dilation sweeps.
void jfa_dilate(ImageBuffer& image, const std::vector<uint8_t>& coverage_mask, uint32_t padding_px);

// Batch JFA dilation reusing a single computed Voronoi nearest-seed table across all baked maps!
void jfa_dilate_batch(std::vector<ImageBuffer*> images,
                      const std::vector<uint8_t>& coverage_mask,
                      uint32_t width,
                      uint32_t height,
                      uint32_t padding_px);

} // namespace bbake
