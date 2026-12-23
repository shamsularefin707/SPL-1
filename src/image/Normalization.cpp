#include "Normalization.h"
#include "Grayscale.h"
#include "Resize.h"
#include "Contrast.h"
#include "Histogram.h"
#include <stdexcept>

namespace fer {

Image preprocessForFER(
    const Image& input,
    double lowPct,
    double highPct
) {
    if (!input.isValid()) {
        throw std::invalid_argument("preprocessForFER: Input image is empty or invalid.");
    }

    Image gray = toGrayscale(input);

    Image resized = resize(gray, FER_TARGET_WIDTH, FER_TARGET_HEIGHT, InterpolationMethod::BILINEAR);

    Image contrasted = percentileContrastStretch(resized, lowPct, highPct);

    Image normalized = equalizeHistogram(contrasted);

    return normalized;
}

Image preprocessForFER(
    const Image& input,
    uint8_t contrastLow,
    uint8_t contrastHigh,
    bool autoContrast
) {
    if (!input.isValid()) {
        throw std::invalid_argument("preprocessForFER: Input image is empty or invalid.");
    }

    Image gray = toGrayscale(input);

    Image resized = resize(gray, FER_TARGET_WIDTH, FER_TARGET_HEIGHT, InterpolationMethod::BILINEAR);

    Image contrasted = autoContrast
        ? autoContrastStretch(resized)
        : contrastStretch(resized, contrastLow, contrastHigh);

    Image normalized = equalizeHistogram(contrasted);

    return normalized;
}

} // namespace fer
