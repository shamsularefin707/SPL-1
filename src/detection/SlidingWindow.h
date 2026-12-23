#pragma once

#include "image/Image.h"
#include "BoundingBox.h"
#include "FaceTemplate.h"
#include "Similarity.h"
#include <vector>

namespace fer {

class SlidingWindow {
public:
    static std::vector<BoundingBox> scan(const Image& image,
                                         const FaceTemplate& tmpl,
                                         int strideX = 4,
                                         int strideY = 4,
                                         double threshold = 0.58,
                                         const IntegralImage* ii = nullptr,
                                         double znccWeight = 0.55,
                                         double structWeight = 0.45);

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
    // templates[0 .. numPrimaryTemplates) are always evaluated; the rest
    // only at windows whose best primary score is >= secondaryGate.
    // numPrimaryTemplates == 0 evaluates every template everywhere.
};

} // namespace fer
