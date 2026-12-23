#pragma once

#include "BoundingBox.h"
#include "DetectionResult.h"
#include "FaceDetector.h"
#include <string>
#include <vector>
#include <map>

namespace fer {

struct GroundTruthAnnotation {
    std::string imagePath;
    std::vector<BoundingBox> boxes;
    std::vector<bool> isHard;   // Parallel to boxes; true = challenging annotation
};

struct EvaluationMetrics {
    int totalImages{0};
    int totalGroundTruthFaces{0};
    int totalGroundTruthHard{0};
    int totalDetections{0};
    int truePositives{0};
    int falsePositives{0};
    int falseNegatives{0};
    double precision{0.0};
    double recall{0.0};
    double recallAt050{0.0};        // Recall at IoU >= 0.5 (stricter localization check)
    double f1Score{0.0};
    double falsePositivesPerImage{0.0};
    double meanIoU{0.0};
    double totalRuntimeMs{0.0};
    double avgRuntimePerImageMs{0.0};

    std::string summary() const;
};

class DetectionEvaluator {
public:
    // File format:
    // image_path           (relative to project root)
    // x y w h [hard]       (one per face)
    static std::vector<GroundTruthAnnotation> loadGroundTruth(const std::string& path);

    static constexpr const char* kDevGroundTruthPath =
        "data/face_detection/ground_truth.txt";
    static constexpr const char* kHeldOutGroundTruthPath =
        "data/face_detection/heldout/ground_truth.txt";

    static std::vector<GroundTruthAnnotation> getStandardTestDataset();

    // Never use this set for threshold sweeps or parameter selection.
    static std::vector<GroundTruthAnnotation> getHeldOutTestDataset();

    // Original 17-face boxes. For baseline comparison only.
    static std::vector<GroundTruthAnnotation> getHardcodedDataset();

    static EvaluationMetrics evaluate(FaceDetector& detector,
                                      const std::vector<GroundTruthAnnotation>& dataset,
                                      double iouThreshold = 0.35,
                                      bool excludeHard = false,
                                      bool forceGrayscale = false);

    static void writeOverlayImages(FaceDetector& detector,
                                   const std::vector<GroundTruthAnnotation>& dataset,
                                   const std::string& outputDir);

    // Call only with the dev set.
    static std::map<double, EvaluationMetrics> sweepThresholds(
        const FaceDetectionConfig& baseConfig,
        const std::vector<GroundTruthAnnotation>& dataset,
        const std::vector<double>& thresholds,
        double iouThreshold = 0.35);

    static std::map<std::string, EvaluationMetrics> runSkinFilterAblation(
        const FaceDetectionConfig& baseConfig,
        const std::vector<GroundTruthAnnotation>& dataset,
        double iouThreshold = 0.35);

    static std::map<std::string, EvaluationMetrics> runPyramidStrideAblation(
        const FaceDetectionConfig& baseConfig,
        const std::vector<GroundTruthAnnotation>& dataset,
        double iouThreshold = 0.35);

    static std::map<std::string, EvaluationMetrics> runScoringAblation(
        const FaceDetectionConfig& baseConfig,
        const std::vector<GroundTruthAnnotation>& dataset,
        double iouThreshold = 0.35);

    static std::map<std::string, EvaluationMetrics> runNMSAblation(
        const FaceDetectionConfig& baseConfig,
        const std::vector<GroundTruthAnnotation>& dataset,
        double iouThreshold = 0.35);

};

} // namespace fer
