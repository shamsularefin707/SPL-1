#pragma once

#include "Image.h"
#include <cstdint>

namespace fer {

// low == high: pixels < low are 0, pixels >= high are 255.
Image contrastStretch(const Image& input, uint8_t low, uint8_t high);

Image autoContrastStretch(const Image& input);

// Percentile cutoffs (paper Eq. 3).
Image percentileContrastStretch(const Image& input, double lowPct = 1.0, double highPct = 99.0);

} // namespace fer
