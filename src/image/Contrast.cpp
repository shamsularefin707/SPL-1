#include "Contrast.h"
#include <cmath>
#include <array>
#include <algorithm>
#include <stdexcept>

namespace fer {

Image contrastStretch(const Image& input, uint8_t low, uint8_t high) {
    if (!input.isValid()) {
        throw std::invalid_argument("contrastStretch: Input image is empty or invalid.");
    }

    if (low > high) {
        throw std::invalid_argument("contrastStretch: Lower bound (" + std::to_string(low) +
                                     ") cannot exceed upper bound (" + std::to_string(high) + ").");
    }

    std::array<uint8_t, 256> lut;

    if (low == high) {
        for (int v = 0; v < 256; ++v) {
            lut[v] = (v < low) ? 0 : 255;
        }
    } else {
        double range = static_cast<double>(high - low);
        for (int v = 0; v < 256; ++v) {
            if (v <= low) {
                lut[v] = 0;
            } else if (v >= high) {
                lut[v] = 255;
            } else {
                double scaled = ((v - low) / range) * 255.0;
                int rounded = static_cast<int>(std::round(scaled));
                lut[v] = static_cast<uint8_t>(std::clamp(rounded, 0, 255));
            }
        }
    }

    int width = input.width();
    int height = input.height();
    int channels = input.channels();

    Image output(width, height, channels);
    size_t totalBytes = input.totalBytes();
    const uint8_t* inPtr = input.data();
    uint8_t* outPtr = output.data();

    for (size_t i = 0; i < totalBytes; ++i) {
        outPtr[i] = lut[inPtr[i]];
    }

    return output;
}

Image autoContrastStretch(const Image& input) {
    if (!input.isValid()) {
        throw std::invalid_argument("autoContrastStretch: Input image is empty or invalid.");
    }

    size_t totalBytes = input.totalBytes();
    const uint8_t* data = input.data();

    uint8_t minVal = 255;
    uint8_t maxVal = 0;

    for (size_t i = 0; i < totalBytes; ++i) {
        if (data[i] < minVal) minVal = data[i];
        if (data[i] > maxVal) maxVal = data[i];
    }

    if (minVal == maxVal) {
        return input;
    }

    return contrastStretch(input, minVal, maxVal);
}

Image percentileContrastStretch(const Image& input, double lowPct, double highPct) {
    if (!input.isValid()) {
        throw std::invalid_argument("percentileContrastStretch: Input image is empty or invalid.");
    }

    if (lowPct >= highPct || lowPct < 0.0 || highPct > 100.0) {
        return input;
    }

    size_t totalBytes = input.totalBytes();
    if (totalBytes == 0) {
        return input;
    }

    const uint8_t* data = input.data();

    std::array<size_t, 256> hist = {0};
    uint8_t minVal = 255;
    uint8_t maxVal = 0;
    for (size_t i = 0; i < totalBytes; ++i) {
        uint8_t val = data[i];
        hist[val]++;
        if (val < minVal) minVal = val;
        if (val > maxVal) maxVal = val;
    }

    if (minVal == maxVal) {
        return input;
    }

    double lowTarget = (lowPct / 100.0) * static_cast<double>(totalBytes);
    double highTarget = (highPct / 100.0) * static_cast<double>(totalBytes);

    uint8_t lowVal = minVal;
    uint8_t highVal = maxVal;
    size_t cum = 0;
    bool foundLow = false;

    for (int v = 0; v < 256; ++v) {
        cum += hist[v];
        if (!foundLow && static_cast<double>(cum) >= lowTarget) {
            lowVal = static_cast<uint8_t>(v);
            foundLow = true;
        }
        if (static_cast<double>(cum) >= highTarget) {
            highVal = static_cast<uint8_t>(v);
            break;
        }
    }

    if (lowVal >= highVal) {
        return input;
    }

    return contrastStretch(input, lowVal, highVal);
}

} // namespace fer
