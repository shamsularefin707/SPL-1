#pragma once

#include "BoundingBox.h"
#include "DetectionResult.h"
#include <vector>

namespace fer {

class NonMaximumSuppression {
public:
    static std::vector<BoundingBox> suppress(std::vector<BoundingBox> candidates,
                                             double iouThreshold = 0.3);

    static std::vector<DetectionResult> suppress(std::vector<DetectionResult> candidates,
                                                 double iouThreshold = 0.3);

    static std::vector<DetectionResult> clusterSuppress(std::vector<DetectionResult> candidates,
                                                        double iouThreshold = 0.25,
                                                        int minNeighbors = 2);

    static std::vector<DetectionResult> dropNested(std::vector<DetectionResult> detections,
                                                   double containmentFraction = 0.7);

    static std::vector<DetectionResult> dropCenterNested(std::vector<DetectionResult> detections,
                                                         double maxAreaRatio = 0.50);

    // B is dropped when a larger, more confident A has area(B) <= maxAreaRatio * area(A)
    // and B's centre lies inside A expanded by the margins.
    static std::vector<DetectionResult> dropFaceFragments(std::vector<DetectionResult> detections,
                                                          double maxAreaRatio = 0.35,
                                                          double verticalMargin = 0.60,
                                                          double horizontalMargin = 0.15);
};

} // namespace fer
