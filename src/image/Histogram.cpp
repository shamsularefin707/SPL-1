#include "Histogram.h"
#include <cmath>
#include <array>
#include <algorithm>
#include <stdexcept>

namespace fer {

std::vector<uint32_t> calculateHistogram(const Image& image) {
    if (!image.isValid()) {
        throw std::invalid_argument("calculateHistogram: Image is empty or invalid.");
    }
    if (image.channels() != 1) {
        throw std::invalid_argument("calculateHistogram: Histogram calculation requires a 1-channel grayscale image (received " +
                                     std::to_string(image.channels()) + " channels).");
    }

    std::vector<uint32_t> hist(256, 0);
    size_t total = image.totalPixels();
    const uint8_t* ptr = image.data();

    for (size_t i = 0; i < total; ++i) {
        hist[ptr[i]]++;
    }

    return hist;
}

std::vector<uint32_t> calculateCDF(const std::vector<uint32_t>& histogram) {
    if (histogram.size() != 256) {
        throw std::invalid_argument("calculateCDF: Expected 256-bin histogram, but received " +
                                     std::to_string(histogram.size()) + " bins.");
    }

    std::vector<uint32_t> cdf(256, 0);
    cdf[0] = histogram[0];
    for (size_t i = 1; i < 256; ++i) {
        cdf[i] = cdf[i - 1] + histogram[i];
    }

    return cdf;
}

Image equalizeHistogram(const Image& input) {
    if (!input.isValid()) {
        throw std::invalid_argument("equalizeHistogram: Image is empty or invalid.");
    }
    if (input.channels() != 1) {
        throw std::invalid_argument("equalizeHistogram: Histogram equalization requires a 1-channel grayscale image (received " +
                                     std::to_string(input.channels()) + " channels).");
    }

    size_t totalPixels = input.totalPixels();
    if (totalPixels == 0) {
        return input;
    }

    std::vector<uint32_t> hist = calculateHistogram(input);

    std::vector<uint32_t> cdf = calculateCDF(hist);

    uint32_t cdfMin = 0;
    for (int i = 0; i < 256; ++i) {
        if (cdf[i] > 0) {
            cdfMin = cdf[i];
            break;
        }
    }

    // If all pixels have the exact same intensity, cdfMin == totalPixels.
    // Denominator (totalPixels - cdfMin) becomes 0.
    if (cdfMin >= totalPixels) {
        return input;
    }

    std::array<uint8_t, 256> lut;
    double denominator = static_cast<double>(totalPixels - cdfMin);

    for (int i = 0; i < 256; ++i) {
        if (cdf[i] < cdfMin) {
            lut[i] = 0;
        } else {
            double normalized = ((cdf[i] - cdfMin) / denominator) * 255.0;
            int rounded = static_cast<int>(std::round(normalized));
            lut[i] = static_cast<uint8_t>(std::clamp(rounded, 0, 255));
        }
    }

    Image output(input.width(), input.height(), 1);
    const uint8_t* inPtr = input.data();
    uint8_t* outPtr = output.data();

    for (size_t i = 0; i < totalPixels; ++i) {
        outPtr[i] = lut[inPtr[i]];
    }

    return output;
}

} // namespace fer
