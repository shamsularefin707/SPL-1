#include "detection/Evaluation.h"
#include <iostream>
#include <iomanip>
#include <map>
#include <string>
#include <vector>

static void printAblationTable(const std::map<std::string, fer::EvaluationMetrics>& results,
                               const std::string& header) {
    std::cout << "\n" << std::string(90, '=') << "\n";
    std::cout << "  " << header << "\n";
    std::cout << std::string(90, '=') << "\n";
    std::cout << std::left << std::setw(45) << "Variant"
              << std::right
              << std::setw(6)  << "Dets"
              << std::setw(5)  << "TP"
              << std::setw(5)  << "FP"
              << std::setw(5)  << "FN"
              << std::setw(10) << "Prec%"
              << std::setw(9)  << "Rec%"
              << std::setw(8)  << "R@0.5"
              << std::setw(8)  << "F1"
              << std::setw(8)  << "IoU"
              << std::setw(10) << "ms tot" << "\n";
    std::cout << std::string(90, '-') << "\n";

    for (const auto& [label, m] : results) {
        std::cout << std::left << std::setw(45) << label
                  << std::right << std::fixed
                  << std::setprecision(0) << std::setw(6)  << m.totalDetections
                  << std::setw(5) << m.truePositives
                  << std::setw(5) << m.falsePositives
                  << std::setw(5) << m.falseNegatives
                  << std::setprecision(1) << std::setw(9)  << (m.precision * 100.0) << "%"
                  << std::setw(8) << (m.recall    * 100.0) << "%"
                  << std::setw(8) << (m.recallAt050 * 100.0) << "%"
                  << std::setprecision(3) << std::setw(8)  << m.f1Score
                  << std::setw(8)  << m.meanIoU
                  << std::setprecision(0) << std::setw(10) << m.totalRuntimeMs << "\n";
    }
    std::cout << std::string(90, '=') << "\n";
}

static void printSweep(const std::map<double, fer::EvaluationMetrics>& sweep) {
    const int col = 10;
    std::cout << std::string(110, '-') << "\n";
    std::cout << std::right
              << std::setw(12) << "Threshold"
              << std::setw(col) << "Dets"
              << std::setw(col-2) << "TP"
              << std::setw(col-2) << "FP"
              << std::setw(col-2) << "FN"
              << std::setw(col+1) << "Prec%"
              << std::setw(col)   << "Rec%"
              << std::setw(col)   << "R@0.5"
              << std::setw(col)   << "F1"
              << std::setw(col)   << "MeanIoU"
              << std::setw(col+2) << "Runtime(ms)" << "\n";
    std::cout << std::string(110, '-') << "\n";

    for (const auto& [thresh, m] : sweep) {
        std::cout << std::fixed
                  << std::setprecision(2) << std::setw(12) << thresh
                  << std::setw(col)       << m.totalDetections
                  << std::setw(col-2)     << m.truePositives
                  << std::setw(col-2)     << m.falsePositives
                  << std::setw(col-2)     << m.falseNegatives
                  << std::setprecision(1)
                  << std::setw(col)       << (m.precision * 100.0) << "%"
                  << std::setw(col-1)     << (m.recall * 100.0) << "%"
                  << std::setw(col-1)     << (m.recallAt050 * 100.0) << "%"
                  << std::setprecision(3) << std::setw(col)     << m.f1Score
                  << std::setprecision(3) << std::setw(col)     << m.meanIoU
                  << std::setprecision(0) << std::setw(col+2)   << m.totalRuntimeMs << "\n";
    }
    std::cout << std::string(110, '-') << "\n";
}

int main(int argc, char* argv[]) {
    bool fullAblations = true;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--quick") {
            fullAblations = false;
        }
    }

    std::cout << "=================================================================\n";
    std::cout << "  Face Detection Benchmark & Evaluation Framework\n";
    std::cout << "  Dev set: data/face_detection/ground_truth.txt\n";
    std::cout << "  Held-out: data/face_detection/heldout/ground_truth.txt\n";
    std::cout << "  IoU matching: 0.35 (also report recall at 0.50)\n";
    std::cout << "  NOTE: Threshold sweeps and parameter tuning use DEV only.\n";
    std::cout << "=================================================================\n\n";

    auto dev = fer::DetectionEvaluator::getStandardTestDataset();
    int nFaces = 0;
    int nHard = 0;
    for (const auto& a : dev) {
        nFaces += static_cast<int>(a.boxes.size());
        for (bool h : a.isHard) {
            if (h) nHard++;
        }
    }
    std::cout << "Loaded DEV ground truth: " << dev.size() << " images, "
              << nFaces << " faces (" << nHard << " hard).\n";

    auto heldout = fer::DetectionEvaluator::getHeldOutTestDataset();
    int nHeldFaces = 0;
    for (const auto& a : heldout) {
        nHeldFaces += static_cast<int>(a.boxes.size());
    }
    if (heldout.empty() || nHeldFaces == 0) {
        std::cout << "HELD-OUT SET IS EMPTY: no annotated held-out images yet. "
                     "Skipping held-out metrics. Do not invent boxes.\n\n";
    } else {
        std::cout << "Loaded HELD-OUT ground truth: " << heldout.size() << " images, "
                  << nHeldFaces << " faces.\n\n";
    }

    fer::FaceDetectionConfig config;

    std::cout << "Detector defaults:\n"
              << "  pyramidScaleFactor       = " << config.pyramidScaleFactor << "\n"
              << "  similarityThreshold      = " << config.similarityThreshold << "\n"
              << "  stride                   = " << config.strideX << "\n"
              << "  nestedContainmentThreshold = " << config.nestedContainmentThreshold << "\n"
              << "  skinHardRejectRatio      = " << config.skinHardRejectRatio << "\n"
              << "  znccWeight/structureWeight = " << config.znccWeight << " / "
              << config.structureWeight << "\n\n";

    fer::FaceDetector detector(config);

    std::cout << "=================================================================\n";
    std::cout << "  SECTION 1a: DEV evaluation (file GT, all faces incl. hard)\n";
    std::cout << "=================================================================\n";
    fer::EvaluationMetrics devAll = fer::DetectionEvaluator::evaluate(detector, dev, 0.35, false);
    std::cout << "\n" << devAll.summary() << "\n";

    std::cout << "=================================================================\n";
    std::cout << "  SECTION 1b: DEV evaluation EXCLUDING hard faces (face4, face5)\n";
    std::cout << "=================================================================\n";
    fer::EvaluationMetrics devEasy = fer::DetectionEvaluator::evaluate(detector, dev, 0.35, true);
    std::cout << "\n" << devEasy.summary() << "\n";

    std::cout << "=================================================================\n";
    std::cout << "  SECTION 1c: Same detector vs LEGACY hardcoded 17-face GT\n";
    std::cout << "=================================================================\n";
    auto legacy = fer::DetectionEvaluator::getHardcodedDataset();
    fer::EvaluationMetrics legacyM = fer::DetectionEvaluator::evaluate(detector, legacy, 0.35, false);
    std::cout << "\n" << legacyM.summary() << "\n";

    std::cout << "=================================================================\n";
    std::cout << "  SECTION 1d: DEV evaluation in GRAYSCALE MODE (in-memory toGrayscale)\n";
    std::cout << "=================================================================\n";
    fer::EvaluationMetrics devGray = fer::DetectionEvaluator::evaluate(detector, dev, 0.35, false, true);
    std::cout << "\n" << devGray.summary() << "\n";

    std::cout << "------------------------------------------------------------------------------------------\n";
    std::cout << "  COLOR vs. GRAYSCALE MODE COMPARISON (DEV, IoU >= 0.35)\n";
    std::cout << "------------------------------------------------------------------------------------------\n";
    std::cout << std::left << std::setw(18) << "Mode"
              << std::right
              << std::setw(6)  << "Dets"
              << std::setw(5)  << "TP"
              << std::setw(5)  << "FP"
              << std::setw(5)  << "FN"
              << std::setw(10) << "Prec%"
              << std::setw(9)  << "Rec%"
              << std::setw(8)  << "R@0.5"
              << std::setw(8)  << "F1"
              << std::setw(8)  << "IoU"
              << std::setw(10) << "ms tot" << "\n";
    std::cout << std::string(86, '-') << "\n";
    auto printCompRow = [](const std::string& name, const fer::EvaluationMetrics& m) {
        std::cout << std::left << std::setw(18) << name
                  << std::right << std::fixed
                  << std::setprecision(0) << std::setw(6)  << m.totalDetections
                  << std::setw(5) << m.truePositives
                  << std::setw(5) << m.falsePositives
                  << std::setw(5) << m.falseNegatives
                  << std::setprecision(1) << std::setw(9)  << (m.precision * 100.0) << "%"
                  << std::setw(8) << (m.recall    * 100.0) << "%"
                  << std::setw(8) << (m.recallAt050 * 100.0) << "%"
                  << std::setprecision(3) << std::setw(8)  << m.f1Score
                  << std::setw(8)  << m.meanIoU
                  << std::setprecision(0) << std::setw(10) << m.totalRuntimeMs << "\n";
    };
    printCompRow("Color (Default)", devAll);
    printCompRow("Grayscale", devGray);
    std::cout << "------------------------------------------------------------------------------------------\n\n";

    const std::string overlayDir = "test_output/evaluation";
    std::cout << "Writing GT (red) + detection (green) overlays to " << overlayDir << "/\n";
    fer::DetectionEvaluator::writeOverlayImages(detector, dev, overlayDir);
    std::cout << "PLEASE REVIEW the overlay BMPs visually. Ground-truth boxes were drawn by eye\n"
              << "and must not be assumed correct until you check every image.\n\n";

    if (!heldout.empty() && nHeldFaces > 0) {
        std::cout << "=================================================================\n";
        std::cout << "  HELD-OUT evaluation (not used for tuning)\n";
        std::cout << "=================================================================\n";
        fer::EvaluationMetrics heldM = fer::DetectionEvaluator::evaluate(detector, heldout, 0.35, false);
        std::cout << "\n" << heldM.summary() << "\n";
    }

    // v2 = the detector before the roll / two-class upgrade, reproduced by switching the v3
    // additions off (upright view only, one-class face space, full resolution, raw square box).
    {
        fer::FaceDetectionConfig v2 = config;
        v2.rollAngles = {0.0};
        v2.enableTwoClassVerification = false;
        v2.maxWorkingDimension = 0;
        v2.fragmentMaxAreaRatio = 0.35;
        v2.outputBoxWidthScale = 1.0;
        v2.outputBoxHeightScale = 1.0;
        v2.outputBoxShiftUp = 0.0;
        fer::FaceDetector v2det(v2);
        auto stress = fer::DetectionEvaluator::loadGroundTruth("data/face_detection/stress/ground_truth.txt");

        std::cout << "=================================================================\n";
        std::cout << "  SECTION 1e: v2 (before) vs v3 (after) on DEV, STRESS and HELD-OUT\n";
        std::cout << "  STRESS = tilted / painted faces supplied as failure cases; they were\n";
        std::cout << "  looked at during v3 development, so STRESS is NOT an unbiased set.\n";
        std::cout << "  HELD-OUT = annotated before v3 was run on it, never used for tuning.\n";
        std::cout << "=================================================================\n";
        std::cout << std::left << std::setw(18) << "Set / version" << std::right << std::setw(6) << "Dets"
                  << std::setw(5) << "TP" << std::setw(5) << "FP" << std::setw(5) << "FN" << std::setw(10)
                  << "Prec%" << std::setw(9) << "Rec%" << std::setw(8) << "R@0.5" << std::setw(8) << "F1"
                  << std::setw(8) << "IoU" << std::setw(10) << "ms tot" << "\n";
        std::cout << std::string(86, '-') << "\n";
        struct Named { std::string name; const std::vector<fer::GroundTruthAnnotation>* set; };
        for (const Named& n : {Named{"DEV", &dev}, Named{"STRESS", &stress}, Named{"HELD-OUT", &heldout}}) {
            if (n.set->empty()) continue;
            printCompRow(n.name + " v2", fer::DetectionEvaluator::evaluate(v2det, *n.set, 0.35, false));
            printCompRow(n.name + " v3", fer::DetectionEvaluator::evaluate(detector, *n.set, 0.35, false));
        }
        std::cout << std::string(86, '-') << "\n\n";
    }

    std::cout << "\n=================================================================\n";
    std::cout << "  SECTION 2: Threshold sweep on DEV only\n";
    std::cout << "=================================================================\n";
    std::cout << "\nNOTE: This sweep is the only source for choosing similarityThreshold.\n"
              << "      The held-out set is never used to pick parameters.\n\n";

    std::vector<double> thresholds = {0.50, 0.52, 0.55, 0.56, 0.58, 0.62, 0.66, 0.70};
    auto sweep = fer::DetectionEvaluator::sweepThresholds(config, dev, thresholds, 0.35);
    printSweep(sweep);

    double bestF1 = -1.0;
    double bestThr = config.similarityThreshold;
    for (const auto& [thresh, m] : sweep) {
        if (m.f1Score > bestF1) {
            bestF1 = m.f1Score;
            bestThr = thresh;
        }
    }
    std::cout << "  Best F1 on DEV in this sweep: threshold=" << std::fixed
              << std::setprecision(2) << bestThr << "  F1=" << std::setprecision(3)
              << bestF1 << "\n";
    std::cout << "  FaceDetectionConfig::similarityThreshold default is "
              << config.similarityThreshold
              << " (must match the chosen operating point).\n";

    if (!fullAblations) {
        std::cout << "\n[--quick] Skipping remaining ablations.\n";
        return 0;
    }

    std::cout << "\n\nRunning Skin Filter Ablation (DEV)...\n";
    auto skinAbl = fer::DetectionEvaluator::runSkinFilterAblation(config, dev, 0.35);
    printAblationTable(skinAbl, "SECTION 3: Skin Filter Ablation [DEV, IoU_match=0.35]");

    std::cout << "\n\nRunning Feature Scoring Ablation (DEV)...\n";
    auto scoreAbl = fer::DetectionEvaluator::runScoringAblation(config, dev, 0.35);
    printAblationTable(scoreAbl, "SECTION 4: Feature Scoring Ablation [DEV, IoU_match=0.35]");

    std::cout << "\n\nRunning NMS Ablation (DEV)...\n";
    auto nmsAbl = fer::DetectionEvaluator::runNMSAblation(config, dev, 0.35);
    printAblationTable(nmsAbl, "SECTION 5: NMS Ablation [DEV, IoU_match=0.35]");

    std::cout << "\n\nRunning pyramid scale ablation at stride 4 (DEV; stride 2 not adopted)...\n";
    auto pyrAbl = fer::DetectionEvaluator::runPyramidStrideAblation(config, dev, 0.35);
    printAblationTable(pyrAbl, "SECTION 6: Pyramid scale @ stride 4 [DEV, IoU_match=0.35]");
    std::cout << "\n  Stride 2 is not used: prior analysis found little extra recall and many FPs.\n";

    std::cout << "\n=================================================================\n";
    std::cout << "  EVALUATION COMPLETE\n";
    std::cout << "  Metrics above are for this machine and this GT file.\n";
    std::cout << "  Review overlays in test_output/evaluation/ before treating GT as final.\n";
    std::cout << "=================================================================\n";

    return 0;
}
