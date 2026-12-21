#pragma once

#include "image/Image.h"
#include "BoundingBox.h"
#include "FaceTemplate.h"
#include "Similarity.h"
#include <vector>

namespace fer {

/**
 * @brief Sliding-window scanner moving across an image to identify face candidate regions.
 */
class SlidingWindow {
public:
    /**
     * @brief Scans an image with a single template using configurable strides and threshold.
     *
     * @param image Grayscale image level.
     * @param tmpl FaceTemplate to evaluate.
     * @param strideX Horizontal step size in pixels.
     * @param strideY Vertical step size in pixels.
     * @param threshold Minimum similarity score [0.0, 1.0] to accept a candidate.
     * @param ii Optional precomputed integral image for accelerated structural checks.
     * @return Vector of candidate bounding boxes in local image coordinates.
     */
    static std::vector<BoundingBox> scan(const Image& image,
                                         const FaceTemplate& tmpl,
                                         int strideX = 4,
                                         int strideY = 4,
                                         double threshold = 0.58,
                                         const IntegralImage* ii = nullptr,
                                         double znccWeight = 0.55,
                                         double structWeight = 0.45);

    /**
     * @brief Scans an image with multiple face templates, retaining the highest confidence score
     *        at each location.
     */
    static std::vector<BoundingBox> scanMultiTemplate(const Image& image,
                                                      const std::vector<FaceTemplate>& templates,
                                                      int strideX = 4,
                                                      int strideY = 4,
                                                      double threshold = 0.58,
                                                      const IntegralImage* ii = nullptr,
                                                      double znccWeight = 0.55,
                                                      double structWeight = 0.45,
                                                      size_t numPrimaryTemplates = 0,
                                                      double secondaryGate = 0.0);
    // numPrimaryTemplates / secondaryGate implement a two-level template cascade:
    //   templates[0 .. numPrimaryTemplates) are always evaluated; the remaining ("secondary")
    //   templates are evaluated only at windows whose best primary score is >= secondaryGate.
    //   numPrimaryTemplates == 0 (default) evaluates every template everywhere (old behaviour).
    //   Used for the rotated-template bank: a rolled face still scores moderately on the
    //   upright templates, so the (3x more expensive) rotated copies are only tried where
    //   something face-like already responded.
};

} // namespace fer

