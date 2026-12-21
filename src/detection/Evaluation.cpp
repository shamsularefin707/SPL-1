#include "Evaluation.h"
#include "image/ImageLoader.h"
#include "image/ImageProcessing.h"
#include <iostream>
#include <iomanip>
#include <sstream>
#include <fstream>
#include <chrono>
#include <cmath>
#include <cctype>
#include <algorithm>
#include <filesystem>

namespace fs = std::filesystem;

namespace fer {

// ---------------------------------------------------------------------------
// EvaluationMetrics::summary
// ---------------------------------------------------------------------------

std::string EvaluationMetrics::summary() const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "Images Processed:       " << totalImages << "\n";
    oss << "Ground Truth Faces:     " << totalGroundTruthFaces;
    if (totalGroundTruthHard > 0) {
        oss << "  (" << totalGroundTruthHard << " hard)";
    }
    oss << "\n";
    oss << "Total Detections:       " << totalDetections << "\n";
    oss << "True Positives (TP):    " << truePositives << "\n";
    oss << "False Positives (FP):   " << falsePositives << "\n";
    oss << "False Negatives (FN):   " << falseNegatives << "\n";
    oss << "Precision:              " << precision
        << " (" << std::setprecision(1) << precision * 100.0 << "%)\n";
    oss << "Recall @IoU>=0.35:      " << std::setprecision(4) << recall
        << " (" << std::setprecision(1) << recall * 100.0 << "%)\n";
    oss << "Recall @IoU>=0.50:      " << std::setprecision(4) << recallAt050
        << " (" << std::setprecision(1) << recallAt050 * 100.0 << "%)\n";
    oss << "F1 Score:               " << std::setprecision(4) << f1Score << "\n";
    oss << "False Positives / Image:" << std::setprecision(2) << falsePositivesPerImage << "\n";
    oss << "Mean IoU of TP:         " << std::setprecision(4) << meanIoU << "\n";
    oss << "Total Runtime:          " << std::setprecision(1) << totalRuntimeMs << " ms\n";
    oss << "Avg Runtime / Image:    " << std::setprecision(1) << avgRuntimePerImageMs << " ms\n";
    return oss.str();
}

// ---------------------------------------------------------------------------
// DetectionEvaluator::loadGroundTruth
// ---------------------------------------------------------------------------

std::vector<GroundTruthAnnotation> DetectionEvaluator::loadGroundTruth(const std::string& path) {
    std::vector<GroundTruthAnnotation> result;

    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "[WARN] loadGroundTruth: cannot open \"" << path << "\"\n";
        return result;
    }

    GroundTruthAnnotation current;
    bool havePath = false;

    auto flushCurrent = [&]() {
        if (havePath) {
            result.push_back(std::move(current));
            current = GroundTruthAnnotation{};
            havePath = false;
        }
    };

    std::string line;
    while (std::getline(file, line)) {
        // Strip CR (Windows files)
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }

        // Skip blank lines and comments
        if (line.empty() || line[0] == '#') {
            continue;
        }

        // Determine if line is an image path or a box line.
        // A box line starts with a digit.
        if (!line.empty() && (std::isdigit(static_cast<unsigned char>(line[0])))) {
            // Parse: x y w h [hard]
            std::istringstream iss(line);
            int x = 0, y = 0, w = 0, h = 0;
            std::string extra;
            if (!(iss >> x >> y >> w >> h)) {
                std::cerr << "[WARN] loadGroundTruth: bad box line: \"" << line << "\"\n";
                continue;
            }
            bool hard = false;
            if (iss >> extra && extra == "hard") {
                hard = true;
            }
            if (!havePath) {
                std::cerr << "[WARN] loadGroundTruth: box line before image path: \"" << line << "\"\n";
                continue;
            }
            current.boxes.emplace_back(x, y, w, h, 1.0);
            current.isHard.push_back(hard);
        } else {
            // New image path — flush previous
            flushCurrent();
            current.imagePath = line;
            havePath = true;
        }
    }
    flushCurrent();

    return result;
}

// ---------------------------------------------------------------------------
// DetectionEvaluator::getHardcodedDataset (fallback, original 17-face set)
// ---------------------------------------------------------------------------

std::vector<GroundTruthAnnotation> DetectionEvaluator::getHardcodedDataset() {
    // Original hardcoded boxes kept verbatim as a fallback.
    // These are the pre-correction boxes (17 faces).
    // Prefer loading from ground_truth.txt whenever possible.
    auto mk = [](int x, int y, int w, int h) { return BoundingBox(x, y, w, h, 1.0); };

    std::vector<GroundTruthAnnotation> ds;
    auto add = [&](std::string path, std::vector<BoundingBox> boxes) {
        GroundTruthAnnotation a;
        a.imagePath = std::move(path);
        a.boxes = std::move(boxes);
        a.isHard.assign(a.boxes.size(), false);
        ds.push_back(std::move(a));
    };

    add("data/face_detection/single_face/face1.bmp",    { mk(110, 200, 390, 440) });
    add("data/face_detection/single_face/face2.bmp",    { mk(130,  90, 250, 260) });
    add("data/face_detection/single_face/face3.bmp",    { mk(135,  30, 140, 150) });
    add("data/face_detection/single_face/face4.bmp",    { mk(215, 205, 165, 175) });
    add("data/face_detection/single_face/face5.bmp",    { mk(150, 140, 220, 240) });
    add("data/face_detection/single_face/images.bmp",   { mk(130,  75, 225, 245) });
    add("data/face_detection/different_sizes/close_face.bmp",   { mk( 70,  70, 500, 580) });
    add("data/face_detection/different_sizes/distant_face.bmp", { mk(645, 360, 155, 185) });
    add("data/face_detection/multiple_faces/group1.bmp",
        { mk( 90, 160, 170, 190), mk(325,  60, 175, 195), mk(505, 160, 175, 195) });
    add("data/face_detection/multiple_faces/group2.bmp",
        { mk( 30,  70, 140, 150), mk(170,  80, 120, 130), mk(400,  70, 130, 140) });
    add("data/face_detection/multiple_faces/group3.bmp",
        { mk( 60,  10, 110, 130), mk(270,  10, 150, 170), mk(540,  10, 140, 160) });
    add("data/face_detection/no_face/no_face1.bmp", {});
    add("data/face_detection/no_face/scenery.bmp",  {});

    return ds;
}

// ---------------------------------------------------------------------------
// DetectionEvaluator::getStandardTestDataset
// ---------------------------------------------------------------------------

static std::string resolveExistingPath(const std::string& path) {
    if (fs::exists(path)) {
        return path;
    }
    if (fs::exists("../" + path)) {
        return "../" + path;
    }
    return {};
}

std::vector<GroundTruthAnnotation> DetectionEvaluator::getStandardTestDataset() {
    // Prefer file-based ground truth (corrected boxes, 21 faces).
    std::string gtPath = resolveExistingPath(kDevGroundTruthPath);
    if (!gtPath.empty()) {
        return loadGroundTruth(gtPath);
    }
    std::cerr << "[WARN] getStandardTestDataset: ground_truth.txt not found; "
                 "using hardcoded 17-face fallback.\n";
    return getHardcodedDataset();
}

std::vector<GroundTruthAnnotation> DetectionEvaluator::getHeldOutTestDataset() {
    std::string gtPath = resolveExistingPath(kHeldOutGroundTruthPath);
    if (gtPath.empty()) {
        return {};
    }
    return loadGroundTruth(gtPath);
}

// ---------------------------------------------------------------------------
// DetectionEvaluator::evaluate
// ---------------------------------------------------------------------------

EvaluationMetrics DetectionEvaluator::evaluate(FaceDetector& detector,
                                               const std::vector<GroundTruthAnnotation>& dataset,
                                               double iouThreshold,
                                               bool excludeHard,
                                               bool forceGrayscale) {
    EvaluationMetrics metrics;
    metrics.totalImages = static_cast<int>(dataset.size());

    double totalIoUSum = 0.0;
    int matchedCount = 0;
    int truePositivesAt050 = 0;

    auto startTime = std::chrono::high_resolution_clock::now();

    for (const auto& item : dataset) {
        GroundTruthAnnotation used = item;
        if (excludeHard) {
            GroundTruthAnnotation filtered;
            filtered.imagePath = item.imagePath;
            for (size_t i = 0; i < item.boxes.size(); ++i) {
                bool hard = (i < item.isHard.size()) && item.isHard[i];
                if (hard) {
                    continue;
                }
                filtered.boxes.push_back(item.boxes[i]);
                filtered.isHard.push_back(false);
            }
            used = std::move(filtered);
        }

        metrics.totalGroundTruthFaces += static_cast<int>(used.boxes.size());
        for (bool h : used.isHard) {
            if (h) metrics.totalGroundTruthHard++;
        }

        Image img;
        std::string actualPath = used.imagePath;
        if (!fs::exists(actualPath) && fs::exists("../" + actualPath)) {
            actualPath = "../" + actualPath;
        }
        try {
            img = ImageLoader::loadBMP(actualPath);
        } catch (...) {
            std::cerr << "[WARN]: Unable to load evaluation image: " << used.imagePath << "\n";
            continue;
        }

        // In-memory conversion to grayscale for gray-mode evaluation (no disk files written)
        if (forceGrayscale && img.channels() > 1) {
            img = toGrayscale(img);
        }

        std::vector<DetectionResult> detections = detector.detectFaces(img);
        metrics.totalDetections += static_cast<int>(detections.size());

        // Sort detections descending by confidence with deterministic tie-breaking
        auto sortedDets = detections;
        std::sort(sortedDets.begin(), sortedDets.end(), [](const DetectionResult& a, const DetectionResult& b) {
            if (std::abs(a.confidence - b.confidence) > 1e-7) {
                return a.confidence > b.confidence;
            }
            if (a.box.x != b.box.x) return a.box.x < b.box.x;
            if (a.box.y != b.box.y) return a.box.y < b.box.y;
            if (a.box.width != b.box.width) return a.box.width < b.box.width;
            return a.box.height < b.box.height;
        });

        // Match detections against ground truth (1-to-1 matching, greedy by confidence)
        std::vector<bool> gtMatched(used.boxes.size(), false);
        std::vector<bool> gtMatchedAt050(used.boxes.size(), false);

        for (const auto& det : sortedDets) {
            double bestIoU = 0.0;
            int bestGtIdx = -1;

            for (size_t g = 0; g < used.boxes.size(); ++g) {
                if (gtMatched[g]) continue;
                double curIoU = det.box.intersectionOverUnion(used.boxes[g]);
                if (curIoU > bestIoU) {
                    bestIoU = curIoU;
                    bestGtIdx = static_cast<int>(g);
                }
            }

            if (bestIoU >= iouThreshold && bestGtIdx >= 0) {
                gtMatched[bestGtIdx] = true;
                metrics.truePositives++;
                totalIoUSum += bestIoU;
                matchedCount++;
                // Also check strict localization (IoU >= 0.5)
                if (bestIoU >= 0.5 && !gtMatchedAt050[bestGtIdx]) {
                    gtMatchedAt050[bestGtIdx] = true;
                    truePositivesAt050++;
                }
            } else {
                metrics.falsePositives++;
            }
        }

        // Unmatched GT boxes are false negatives
        for (bool matched : gtMatched) {
            if (!matched) {
                metrics.falseNegatives++;
            }
        }
    }

    auto endTime = std::chrono::high_resolution_clock::now();
    metrics.totalRuntimeMs = std::chrono::duration<double, std::milli>(endTime - startTime).count();
    metrics.avgRuntimePerImageMs = (metrics.totalImages > 0)
                                    ? (metrics.totalRuntimeMs / metrics.totalImages)
                                    : 0.0;

    int totalReported = metrics.truePositives + metrics.falsePositives;
    metrics.precision = (totalReported > 0)
                        ? static_cast<double>(metrics.truePositives) / totalReported
                        : 0.0;

    int totalReal = metrics.truePositives + metrics.falseNegatives;
    metrics.recall = (totalReal > 0)
                     ? static_cast<double>(metrics.truePositives) / totalReal
                     : 0.0;

    metrics.recallAt050 = (metrics.totalGroundTruthFaces > 0)
                          ? static_cast<double>(truePositivesAt050) / metrics.totalGroundTruthFaces
                          : 0.0;

    if (metrics.precision + metrics.recall > 1e-6) {
        metrics.f1Score = (2.0 * metrics.precision * metrics.recall) / (metrics.precision + metrics.recall);
    } else {
        metrics.f1Score = 0.0;
    }

    metrics.falsePositivesPerImage = (metrics.totalImages > 0)
                                     ? static_cast<double>(metrics.falsePositives) / metrics.totalImages
                                     : 0.0;

    metrics.meanIoU = (matchedCount > 0) ? (totalIoUSum / matchedCount) : 0.0;

    return metrics;
}

// ---------------------------------------------------------------------------
// DetectionEvaluator::writeOverlayImages
// ---------------------------------------------------------------------------

void DetectionEvaluator::writeOverlayImages(FaceDetector& detector,
                                             const std::vector<GroundTruthAnnotation>& dataset,
                                             const std::string& outputDir) {
    fs::create_directories(outputDir);

    for (const auto& item : dataset) {
        std::string actualPath = item.imagePath;
        if (!fs::exists(actualPath) && fs::exists("../" + actualPath)) {
            actualPath = "../" + actualPath;
        }

        Image img;
        try {
            img = ImageLoader::loadBMP(actualPath);
        } catch (...) {
            std::cerr << "[WARN] writeOverlayImages: cannot load " << item.imagePath << "\n";
            continue;
        }

        // Run detector
        auto detections = detector.detectFaces(img);
        std::vector<BoundingBox> detBoxes;
        detBoxes.reserve(detections.size());
        for (const auto& d : detections) {
            detBoxes.push_back(d.box);
        }

        // Layer 1: draw GT boxes in red (thickness 3)
        Image annotated = drawBoundingBoxes(img, item.boxes, 220, 30, 30, 3);
        // Layer 2: draw detection boxes in green (thickness 2)
        annotated = drawBoundingBoxes(annotated, detBoxes, 30, 220, 30, 2);

        // Output filename
        fs::path stem = fs::path(item.imagePath).stem();
        fs::path outFile = fs::path(outputDir) / (stem.string() + "_eval.bmp");
        try {
            ImageLoader::saveBMP(outFile.string(), annotated);
        } catch (const std::exception& e) {
            std::cerr << "[WARN] writeOverlayImages: cannot save " << outFile << ": " << e.what() << "\n";
        }
    }
}

// ---------------------------------------------------------------------------
// Ablation runners
// ---------------------------------------------------------------------------

std::map<double, EvaluationMetrics> DetectionEvaluator::sweepThresholds(
    const FaceDetectionConfig& baseConfig,
    const std::vector<GroundTruthAnnotation>& dataset,
    const std::vector<double>& thresholds,
    double iouThreshold) {

    // NOTE: sweepThresholds must only be called with the dev set.
    // Do not pass the held-out set here.
    std::map<double, EvaluationMetrics> results;
    for (double thresh : thresholds) {
        FaceDetectionConfig cfg = baseConfig;
        cfg.similarityThreshold = thresh;
        FaceDetector det(cfg);
        results[thresh] = evaluate(det, dataset, iouThreshold);
    }
    return results;
}

std::map<std::string, EvaluationMetrics> DetectionEvaluator::runSkinFilterAblation(
    const FaceDetectionConfig& baseConfig,
    const std::vector<GroundTruthAnnotation>& dataset,
    double iouThreshold) {

    std::map<std::string, EvaluationMetrics> results;

    {
        FaceDetectionConfig cfg = baseConfig;
        cfg.enableSkinFilter = true;
        cfg.softSkinFilterOnly = false;
        FaceDetector det(cfg);
        results["1. Skin Filter Enabled (Default)"] = evaluate(det, dataset, iouThreshold);
    }
    {
        FaceDetectionConfig cfg = baseConfig;
        cfg.enableSkinFilter = true;
        cfg.softSkinFilterOnly = true;
        FaceDetector det(cfg);
        results["2. Soft Skin Filter (No Hard Cutoff)"] = evaluate(det, dataset, iouThreshold);
    }
    {
        FaceDetectionConfig cfg = baseConfig;
        cfg.enableSkinFilter = false;
        FaceDetector det(cfg);
        results["3. Skin Filter Disabled"] = evaluate(det, dataset, iouThreshold);
    }

    return results;
}

std::map<std::string, EvaluationMetrics> DetectionEvaluator::runPyramidStrideAblation(
    const FaceDetectionConfig& baseConfig,
    const std::vector<GroundTruthAnnotation>& dataset,
    double iouThreshold) {

    std::map<std::string, EvaluationMetrics> results;
    // Stride is held at 4. Stride 2 is not adopted (little recall, many FPs).
    std::vector<double> scaleFactors = {0.85, 0.92};
    std::vector<int> strides = {4};

    for (double scale : scaleFactors) {
        for (int st : strides) {
            FaceDetectionConfig cfg = baseConfig;
            cfg.pyramidScaleFactor = scale;
            cfg.strideX = st;
            cfg.strideY = st;
            FaceDetector det(cfg);
            std::ostringstream oss;
            oss << "Scale " << std::fixed << std::setprecision(2) << scale
                << " | Stride " << st;
            results[oss.str()] = evaluate(det, dataset, iouThreshold);
        }
    }

    return results;
}

std::map<std::string, EvaluationMetrics> DetectionEvaluator::runScoringAblation(
    const FaceDetectionConfig& baseConfig,
    const std::vector<GroundTruthAnnotation>& dataset,
    double iouThreshold) {

    std::map<std::string, EvaluationMetrics> results;

    {
        FaceDetectionConfig cfg = baseConfig;
        cfg.znccWeight = 0.55;
        cfg.structureWeight = 0.45;
        FaceDetector det(cfg);
        results["1. Combined (ZNCC 0.55 + Struct 0.45)"] = evaluate(det, dataset, iouThreshold);
    }
    {
        FaceDetectionConfig cfg = baseConfig;
        cfg.znccWeight = 1.0;
        cfg.structureWeight = 0.0;
        FaceDetector det(cfg);
        results["2. ZNCC Only (Correlation)"] = evaluate(det, dataset, iouThreshold);
    }
    {
        FaceDetectionConfig cfg = baseConfig;
        cfg.znccWeight = 0.0;
        cfg.structureWeight = 1.0;
        FaceDetector det(cfg);
        results["3. Structural Score Only (Sinha)"] = evaluate(det, dataset, iouThreshold);
    }

    return results;
}

std::map<std::string, EvaluationMetrics> DetectionEvaluator::runNMSAblation(
    const FaceDetectionConfig& baseConfig,
    const std::vector<GroundTruthAnnotation>& dataset,
    double iouThreshold) {

    std::map<std::string, EvaluationMetrics> results;

    {
        FaceDetectionConfig cfg = baseConfig;
        cfg.useClusterNMS = false;
        FaceDetector det(cfg);
        results["1. Greedy NMS (IoU 0.30)"] = evaluate(det, dataset, iouThreshold);
    }
    {
        FaceDetectionConfig cfg = baseConfig;
        cfg.useClusterNMS = true;
        cfg.minNeighbors = 1;
        FaceDetector det(cfg);
        results["2. Cluster NMS (minNeighbors = 1)"] = evaluate(det, dataset, iouThreshold);
    }
    {
        FaceDetectionConfig cfg = baseConfig;
        cfg.useClusterNMS = true;
        cfg.minNeighbors = 2;
        FaceDetector det(cfg);
        results["3. Cluster NMS (minNeighbors = 2, Default)"] = evaluate(det, dataset, iouThreshold);
    }
    {
        FaceDetectionConfig cfg = baseConfig;
        cfg.useClusterNMS = true;
        cfg.minNeighbors = 3;
        FaceDetector det(cfg);
        results["4. Cluster NMS (minNeighbors = 3)"] = evaluate(det, dataset, iouThreshold);
    }

    return results;
}

} // namespace fer
