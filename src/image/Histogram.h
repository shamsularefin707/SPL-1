#pragma once

#include "Image.h"
#include <vector>
#include <cstdint>

namespace fer {

std::vector<uint32_t> calculateHistogram(const Image& image);

std::vector<uint32_t> calculateCDF(const std::vector<uint32_t>& histogram);

// LUT[v] = round( ((CDF[v] - CDF_min) / (total_pixels - CDF_min)) * 255.0 )
Image equalizeHistogram(const Image& input);

} // namespace fer
