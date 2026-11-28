#pragma once

#include "BoundingBox.h"

namespace fer {

/**
 * @brief Represents a single face detection result with bounding box and confidence score.
 */
struct DetectionResult {
    BoundingBox box;
    double confidence{0.0};
    int pyramidLevel{0};
    double scale{1.0};

    // Head-roll information (filled by the rotated-image scan, see FaceDetector).
    //   box          : axis-aligned box that contains the (possibly tilted) face, in image pixels
    //   rollDegrees  : in-plane tilt of the face (0 = upright). The face's own axes are the image
    //                  axes rotated by R(rollDegrees) (same convention as fer::RotationFrame), so
    //                  sampleRotatedRect(image, cx, cy, faceWidth, faceHeight, rollDegrees, ...)
    //                  cuts it out upright.
    //   faceWidth/Height : size of the face in its own upright frame (centre = box centre)
    // FaceExtractor uses these to cut out an UPRIGHT face for expression recognition.
    double rollDegrees{0.0};
    int faceWidth{0};
    int faceHeight{0};
    double verifierScore{0.0};   ///< Two-class log-likelihood ratio (face vs non-face), if computed
    // v4: centre of the face BEFORE the box is clamped to the image. A face near the top edge
    // gets its tall box clipped, which moves the box centre down; crops for expression
    // recognition must use the real centre. Negative = not set (use the box centre).
    double centerX{-1.0};
    double centerY{-1.0};

    /// Face centre in image pixels (unclamped when known).
    double faceCenterX() const noexcept { return centerX >= 0.0 ? centerX : box.x + 0.5 * box.width; }
    double faceCenterY() const noexcept { return centerY >= 0.0 ? centerY : box.y + 0.5 * box.height; }

    constexpr DetectionResult() = default;

    constexpr DetectionResult(const BoundingBox& b, double conf, int level = 0, double sc = 1.0)
        : box(b), confidence(conf), pyramidLevel(level), scale(sc),
          faceWidth(b.width), faceHeight(b.height) {
        box.confidence = conf;
    }

    /// Comparison operator for sorting detections in descending order of confidence.
    bool operator>(const DetectionResult& other) const noexcept {
        return confidence > other.confidence;
    }

    bool operator<(const DetectionResult& other) const noexcept {
        return confidence < other.confidence;
    }
};

} // namespace fer
