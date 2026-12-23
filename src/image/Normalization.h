#pragma once

#include "Image.h"
#include <cstdint>

namespace fer {

constexpr int FER_TARGET_WIDTH = 132;
constexpr int FER_TARGET_HEIGHT = 132;

// Preprocessing pipeline from Tawhid et al. 2012.
Image preprocessForFER(
    const Image& input,
    double lowPct = 1.0,
    double highPct = 99.0
);

// Manual threshold or auto min/max contrast stretching.
Image preprocessForFER(
    const Image& input,
    uint8_t contrastLow,
    uint8_t contrastHigh,
    bool autoContrast = false
);

} // namespace fer
