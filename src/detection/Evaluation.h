#pragma once

#include "BoundingBox.h"
#include "DetectionResult.h"
#include "FaceDetector.h"
#include <string>
#include <vector>
#include <map>

namespace fer {

/**
 * @brief Represents a ground-truth bounding box annotation for an image.
 */
struct GroundTruthAnnotation {
    std::string imagePath;
    std::vector<BoundingBox> boxes;
    std::vector<bool> isHard;   ///< Parallel to boxes; true = challenging annotation (e.g. hat, cropped)
};

/**
 * @brief Evaluation metrics for face detection.
 */
struct EvaluationMetrics {
    int totalImages{0};
    int totalGroundTruthFaces{0};
    int totalGroundTruthHard{0};    ///< Count of hard-flagged GT faces
    int totalDetections{0};
    int truePositives{0};
    int falsePositives{0};
    int falseNegatives{0};
    double precision{0.0};
    double recall{0.0};
    double recallAt050{0.0};        ///< Recall at IoU >= 0.5 (stricter localization check)
    double f1Score{0.0};
    double falsePositivesPerImage{0.0};
    double meanIoU{0.0};
    double totalRuntimeMs{0.0};
    double avgRuntimePerImageMs{0.0};

    /// Formats metrics into a readable report string
    std::string summary() const;
};

/**
 * @brief Quantitative evaluation framework for measuring face detection accuracy and performance.
 */
class DetectionEvaluator {
public:
    /**
     * @brief Loads ground-truth annotations from a plain-text file.
     *
     * File format:
     *   image_path           (relative to project root)
     *   x y w h [hard]       (one per face; "hard" = challenging)
     * Blank lines and lines starting with '#' are ignored.
     * Images with no faces have no box lines.
     *
     * @param path Path to the ground truth text file.
     * @return Parsed annotations. Returns empty vector if file is missing.
     */
    static std::vector<GroundTruthAnnotation> loadGroundTruth(const std::string& path);

    static constexpr const char* kDevGroundTruthPath =
        "data/face_detection/ground_truth.txt";
    static constexpr const char* kHeldOutGroundTruthPath =
        "data/face_detection/heldout/ground_truth.txt";

    /**
     * @brief Returns the canonical ground-truth annotations for the dev test set.
     *
     * Loads from data/face_detection/ground_truth.txt if present; falls back to
     * the original hardcoded 17-face set if the file is missing.
     */
    static std::vector<GroundTruthAnnotation> getStandardTestDataset();

    /**
     * @brief Returns held-out ground truth (empty until annotations are added).
     *
     * Never use this set for threshold sweeps or parameter selection.
     */
    static std::vector<GroundTruthAnnotation> getHeldOutTestDataset();

    /**
     * @brief Original hardcoded 17-face boxes (pre-correction). For baseline comparison only.
     */
    static std::vector<GroundTruthAnnotation> getHardcodedDataset();

    /**
     * @brief Evaluates a FaceDetector on a set of annotated test images.
     *
     * Computes recall at both iouThreshold and 0.5.
     *
     * @param detector The FaceDetector to evaluate.
     * @param dataset Ground truth annotations.
     * @param iouThreshold Matching IoU threshold (default: 0.35).
     * @param excludeHard If true, hard-flagged GT faces are omitted (metrics on easy faces only).
     * @return Calculated EvaluationMetrics.
     */
    static EvaluationMetrics evaluate(FaceDetector& detector,
                                      const std::vector<GroundTruthAnnotation>& dataset,
                                      double iouThreshold = 0.35,
                                      bool excludeHard = false,
                                      bool forceGrayscale = false);

    /**
     * @brief Writes overlay images (GT boxes in red, detections in green) to outputDir.
     *
     * Creates outputDir if it does not exist. Overlay images are saved as
     * <stem>_eval.bmp alongside the original filename stem.
     *
     * @param detector The FaceDetector to use.
     * @param dataset Ground truth annotations (provides image paths and GT boxes).
     * @param outputDir Directory to write annotated images into.
     */
    static void writeOverlayImages(FaceDetector& detector,
                                   const std::vector<GroundTruthAnnotation>& dataset,
                                   const std::string& outputDir);

    /**
     * @brief Evaluates detection performance across multiple similarity thresholds.
     *
     * NOTE: Call only with the dev set. Do not sweep on held-out images.
     * Parameter / threshold selection must never use getHeldOutTestDataset().
     *
     * @param baseConfig Base detector configuration.
     * @param dataset Ground truth annotations (dev set).
     * @param thresholds List of similarity thresholds to test.
     * @param iouThreshold Matching IoU threshold.
     * @return Map of threshold -> EvaluationMetrics.
     */
    static std::map<double, EvaluationMetrics> sweepThresholds(
        const FaceDetectionConfig& baseConfig,
        const std::vector<GroundTruthAnnotation>& dataset,
        const std::vector<double>& thresholds,
        double iouThreshold = 0.35);

    /**
     * @brief Evaluates skin filter ablation:
     *        1. Skin Filter Enabled (Default)
     *        2. Soft Skin Filter Only (no hard rejection)
     *        3. Skin Filter Disabled
     */
    static std::map<std::string, EvaluationMetrics> runSkinFilterAblation(
        const FaceDetectionConfig& baseConfig,
        const std::vector<GroundTruthAnnotation>& dataset,
        double iouThreshold = 0.35);

    /**
     * @brief Evaluates pyramid scale factor and sliding window stride ablation.
     */
    static std::map<std::string, EvaluationMetrics> runPyramidStrideAblation(
        const FaceDetectionConfig& baseConfig,
        const std::vector<GroundTruthAnnotation>& dataset,
        double iouThreshold = 0.35);

    /**
     * @brief Evaluates scoring feature ablation:
     *        1. Combined (ZNCC 0.55, Structure 0.45)
     *        2. ZNCC Only (ZNCC 1.0, Structure 0.0)
     *        3. Structural Score Only (ZNCC 0.0, Structure 1.0)
     */
    static std::map<std::string, EvaluationMetrics> runScoringAblation(
        const FaceDetectionConfig& baseConfig,
        const std::vector<GroundTruthAnnotation>& dataset,
        double iouThreshold = 0.35);

    /**
     * @brief Evaluates NMS variants ablation:
     *        1. Greedy NMS
     *        2. Cluster NMS (minNeighbors = 1)
     *        3. Cluster NMS (minNeighbors = 2, Default)
     *        4. Cluster NMS (minNeighbors = 3)
     */
    static std::map<std::string, EvaluationMetrics> runNMSAblation(
        const FaceDetectionConfig& baseConfig,
        const std::vector<GroundTruthAnnotation>& dataset,
        double iouThreshold = 0.35);

};

} // namespace fer
