#include "NonMaximumSuppression.h"
#include <algorithm>
#include <cmath>

namespace fer {

std::vector<BoundingBox> NonMaximumSuppression::suppress(std::vector<BoundingBox> candidates,
                                                         double iouThreshold) {
    if (candidates.empty()) {
        return {};
    }

    // Sort descending by confidence score
    std::sort(candidates.begin(), candidates.end(), [](const BoundingBox& a, const BoundingBox& b) {
        return a.confidence > b.confidence;
    });

    std::vector<BoundingBox> kept;
    std::vector<bool> suppressed(candidates.size(), false);

    for (size_t i = 0; i < candidates.size(); ++i) {
        if (suppressed[i]) continue;

        const auto& current = candidates[i];
        kept.push_back(current);

        for (size_t j = i + 1; j < candidates.size(); ++j) {
            if (suppressed[j]) continue;

            double iou = current.intersectionOverUnion(candidates[j]);
            if (iou > iouThreshold) {
                suppressed[j] = true;
            }
        }
    }

    return kept;
}

std::vector<DetectionResult> NonMaximumSuppression::suppress(std::vector<DetectionResult> candidates,
                                                             double iouThreshold) {
    if (candidates.empty()) {
        return {};
    }

    // Sort descending by confidence score
    std::sort(candidates.begin(), candidates.end(), [](const DetectionResult& a, const DetectionResult& b) {
        return a.confidence > b.confidence;
    });

    std::vector<DetectionResult> kept;
    std::vector<bool> suppressed(candidates.size(), false);

    for (size_t i = 0; i < candidates.size(); ++i) {
        if (suppressed[i]) continue;

        const auto& current = candidates[i];
        kept.push_back(current);

        for (size_t j = i + 1; j < candidates.size(); ++j) {
            if (suppressed[j]) continue;

            double iou = current.box.intersectionOverUnion(candidates[j].box);
            if (iou > iouThreshold) {
                suppressed[j] = true;
            }
        }
    }

    return kept;
}

std::vector<DetectionResult> NonMaximumSuppression::clusterSuppress(std::vector<DetectionResult> candidates,
                                                                    double iouThreshold,
                                                                    int minNeighbors) {
    if (candidates.empty()) {
        return {};
    }

    if (minNeighbors <= 1) {
        return suppress(std::move(candidates), iouThreshold);
    }

    // Sort descending by confidence score
    std::sort(candidates.begin(), candidates.end(), [](const DetectionResult& a, const DetectionResult& b) {
        return a.confidence > b.confidence;
    });

    // Form connected overlap clusters
    std::vector<std::vector<DetectionResult>> clusters;
    for (const auto& cand : candidates) {
        bool added = false;
        for (auto& cluster : clusters) {
            bool matchesCluster = false;
            for (const auto& member : cluster) {
                if (cand.box.intersectionOverUnion(member.box) > iouThreshold) {
                    matchesCluster = true;
                    break;
                }
            }
            if (matchesCluster) {
                cluster.push_back(cand);
                added = true;
                break;
            }
        }
        if (!added) {
            clusters.push_back({cand});
        }
    }

    std::vector<DetectionResult> results;
    for (const auto& cluster : clusters) {
        if (static_cast<int>(cluster.size()) < minNeighbors) {
            continue; // Filter isolated false-positive spikes
        }

        double totalWeight = 0.0;
        double weightedX = 0.0;
        double weightedY = 0.0;
        double weightedW = 0.0;
        double weightedH = 0.0;
        double maxConf = 0.0;
        int bestLevel = 0;
        double bestScale = 1.0;

        for (const auto& d : cluster) {
            double w = std::max(0.01, d.confidence);
            totalWeight += w;
            weightedX += d.box.x * w;
            weightedY += d.box.y * w;
            weightedW += d.box.width * w;
            weightedH += d.box.height * w;

            if (d.confidence > maxConf) {
                maxConf = d.confidence;
                bestLevel = d.pyramidLevel;
                bestScale = d.scale;
            }
        }

        int fusedX = static_cast<int>(std::round(weightedX / totalWeight));
        int fusedY = static_cast<int>(std::round(weightedY / totalWeight));
        int fusedW = static_cast<int>(std::round(weightedW / totalWeight));
        int fusedH = static_cast<int>(std::round(weightedH / totalWeight));

        BoundingBox fusedBox(fusedX, fusedY, fusedW, fusedH, maxConf);
        results.emplace_back(fusedBox, maxConf, bestLevel, bestScale);
    }

    // Final clean-up pass to eliminate overlapping merged clusters
    return suppress(std::move(results), 0.35);
}

std::vector<DetectionResult> NonMaximumSuppression::dropNested(std::vector<DetectionResult> detections,
                                                               double containmentFraction) {
    if (detections.size() < 2 || containmentFraction <= 0.0) {
        return detections;
    }

    std::sort(detections.begin(), detections.end(),
              [](const DetectionResult& a, const DetectionResult& b) {
                  int aa = a.box.area();
                  int ba = b.box.area();
                  if (aa != ba) {
                      return aa > ba;
                  }
                  if (std::abs(a.confidence - b.confidence) > 1e-7) {
                      return a.confidence > b.confidence;
                  }
                  return a.box.x < b.box.x;
              });

    std::vector<DetectionResult> kept;
    kept.reserve(detections.size());
    for (const auto& cand : detections) {
        const int candArea = cand.box.area();
        if (candArea <= 0) {
            continue;
        }
        bool nested = false;
        for (const auto& parent : kept) {
            const int parentArea = parent.box.area();
            if (parentArea <= candArea) {
                continue; // only larger boxes can nest a candidate
            }
            const int inter = cand.box.intersection(parent.box).area();
            if (static_cast<double>(inter) / static_cast<double>(candArea) > containmentFraction) {
                nested = true;
                break;
            }
        }
        if (!nested) {
            kept.push_back(cand);
        }
    }
    return kept;
}

std::vector<DetectionResult> NonMaximumSuppression::dropCenterNested(std::vector<DetectionResult> detections,
                                                                      double maxAreaRatio) {
    if (detections.size() < 2 || maxAreaRatio <= 0.0) {
        return detections;
    }

    // Sort by area descending so parent boxes are evaluated first
    std::sort(detections.begin(), detections.end(),
              [](const DetectionResult& a, const DetectionResult& b) {
                  int aa = a.box.area();
                  int ba = b.box.area();
                  if (aa != ba) {
                      return aa > ba;
                  }
                  if (std::abs(a.confidence - b.confidence) > 1e-7) {
                      return a.confidence > b.confidence;
                  }
                  return a.box.x < b.box.x;
              });

    std::vector<DetectionResult> kept;
    kept.reserve(detections.size());
    for (const auto& cand : detections) {
        const int candArea = cand.box.area();
        if (candArea <= 0) {
            continue;
        }

        int cx = cand.box.x + cand.box.width / 2;
        int cy = cand.box.y + cand.box.height / 2;

        bool suppressed = false;
        for (const auto& parent : kept) {
            const int parentArea = parent.box.area();
            if (parentArea <= candArea) {
                continue;
            }
            if (static_cast<double>(candArea) <= maxAreaRatio * static_cast<double>(parentArea)) {
                if (parent.box.contains(cx, cy)) {
                    suppressed = true;
                    break;
                }
            }
        }
        if (!suppressed) {
            kept.push_back(cand);
        }
    }
    return kept;
}

std::vector<DetectionResult> NonMaximumSuppression::dropFaceFragments(
    std::vector<DetectionResult> detections, double maxAreaRatio, double verticalMargin,
    double horizontalMargin) {
    if (detections.size() < 2 || maxAreaRatio <= 0.0) {
        return detections;
    }
    // Largest first, so every candidate is compared against all boxes that could own it.
    std::stable_sort(detections.begin(), detections.end(),
                     [](const DetectionResult& a, const DetectionResult& b) {
                         return a.box.area() > b.box.area();
                     });
    std::vector<DetectionResult> kept;
    kept.reserve(detections.size());
    for (const auto& cand : detections) {
        const double cx = cand.box.x + 0.5 * cand.box.width;
        const double cy = cand.box.y + 0.5 * cand.box.height;
        bool fragment = false;
        for (const auto& owner : kept) {
            if (static_cast<double>(cand.box.area()) > maxAreaRatio * owner.box.area()) {
                continue;
            }
            // Only a MORE confident box can own a fragment. Otherwise a large false positive
            // (a sofa, foliage) would erase a genuine, smaller face lying next to it.
            if (owner.confidence < cand.confidence) {
                continue;
            }
            const double mx = horizontalMargin * owner.box.width;
            const double my = verticalMargin * owner.box.height;
            if (cx >= owner.box.x - mx && cx <= owner.box.x + owner.box.width + mx &&
                cy >= owner.box.y - my && cy <= owner.box.y + owner.box.height + my) {
                fragment = true;
                break;
            }
        }
        if (!fragment) {
            kept.push_back(cand);
        }
    }
    return kept;
}

} // namespace fer
