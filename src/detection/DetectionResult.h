#pragma once

#include "BoundingBox.h"

namespace fer {

struct DetectionResult {
    BoundingBox box;
    double confidence{0.0};
    int pyramidLevel{0};
    double scale{1.0};

    // box: axis-aligned box that contains the (possibly tilted) face, in image pixels
    // rollDegrees: in-plane tilt of the face (0 = upright)
    // faceWidth/Height: size of the face in its own upright frame
    double rollDegrees{0.0};
    int faceWidth{0};
    int faceHeight{0};
    double verifierScore{0.0};   // Two-class log-likelihood ratio (face vs non-face)
    // Face centre before the box is clamped to the image.
    // Negative = not set (use the box centre).
    double centerX{-1.0};
    double centerY{-1.0};

    double faceCenterX() const noexcept { return centerX >= 0.0 ? centerX : box.x + 0.5 * box.width; }
    double faceCenterY() const noexcept { return centerY >= 0.0 ? centerY : box.y + 0.5 * box.height; }

    constexpr DetectionResult() = default;

    constexpr DetectionResult(const BoundingBox& b, double conf, int level = 0, double sc = 1.0)
        : box(b), confidence(conf), pyramidLevel(level), scale(sc),
          faceWidth(b.width), faceHeight(b.height) {
        box.confidence = conf;
    }

    bool operator>(const DetectionResult& other) const noexcept {
        return confidence > other.confidence;
    }

    bool operator<(const DetectionResult& other) const noexcept {
        return confidence < other.confidence;
    }
};

} // namespace fer
