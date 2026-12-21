#pragma once

#include "BoundingBox.h"
#include "DetectionResult.h"
#include <vector>

namespace fer {

/**
 * @brief Non-Maximum Suppression (NMS) to eliminate redundant overlapping face detections.
 */
class NonMaximumSuppression {
public:
    /**
     * @brief Performs greedy Non-Maximum Suppression on bounding boxes.
     *
     * 1. Sorts boxes in descending order of confidence.
     * 2. Iteratively selects the highest-scoring candidate.
     * 3. Suppresses any remaining candidate whose Intersection over Union (IoU)
     *    with the selected box exceeds iouThreshold.
     *
     * @param candidates Vector of candidate bounding boxes.
     * @param iouThreshold Maximum allowable IoU overlap before suppression (default: 0.3).
     * @return Filtered non-overlapping bounding boxes.
     */
    static std::vector<BoundingBox> suppress(std::vector<BoundingBox> candidates,
                                             double iouThreshold = 0.3);

    /**
     * @brief Performs NMS directly on DetectionResult objects.
     */
    static std::vector<DetectionResult> suppress(std::vector<DetectionResult> candidates,
                                                 double iouThreshold = 0.3);

    /**
     * @brief Performs cluster-based Non-Maximum Suppression with confidence-weighted bounding box fusion.
     *
     * Groups overlapping candidate detections across positions and pyramid scales.
     * Requires at least minNeighbors candidates in a cluster to confirm a face, eliminating isolated
     * false positive spikes while fusing overlapping boxes into an optimal bounding box.
     *
     * @param candidates Vector of candidate detections.
     * @param iouThreshold Overlap threshold to cluster detections.
     * @param minNeighbors Minimum candidate count in a cluster to accept a face.
     * @return Consolidated detection results.
     */
    static std::vector<DetectionResult> clusterSuppress(std::vector<DetectionResult> candidates,
                                                        double iouThreshold = 0.25,
                                                        int minNeighbors = 2);

    /**
     * @brief Drops a detection if more than containmentFraction of its area
     *        lies inside a larger kept box. Equal-area overlaps are left untouched.
     */
    static std::vector<DetectionResult> dropNested(std::vector<DetectionResult> detections,
                                                   double containmentFraction = 0.7);

    /**
     * @brief Drops detection B if B's center lies inside a larger box A and
     *        area(B) <= maxAreaRatio * area(A).
     */
    static std::vector<DetectionResult> dropCenterNested(std::vector<DetectionResult> detections,
                                                         double maxAreaRatio = 0.50);

    /**
     * @brief Removes FACE FRAGMENTS: a detection B is dropped when a larger detection A exists
     *        with area(B) <= maxAreaRatio * area(A) and B's centre lies inside A expanded by
     *        verticalMargin * height(A) above and below and horizontalMargin * width(A) left
     *        and right, AND confidence(A) >= confidence(B).
     *
     * WHY: a verified face produces secondary responses on its own sub-parts — a smiling mouth
     * (dark slit between bright teeth/lips), the forehead/hairline, the chin/beard or the neck
     * just below the jaw. dropCenterNested() only removes those whose centre is INSIDE the
     * face box, so the forehead and chin/neck responses survived (happy.bmp, group1.bmp).
     * Two genuine faces cannot be stacked this tightly at a >= 1:(1/maxAreaRatio) area
     * ratio, so the larger box is kept.  Complexity O(n^2) for n final detections (n is tiny).
     */
    static std::vector<DetectionResult> dropFaceFragments(std::vector<DetectionResult> detections,
                                                          double maxAreaRatio = 0.35,
                                                          double verticalMargin = 0.60,
                                                          double horizontalMargin = 0.15);
};

} // namespace fer

