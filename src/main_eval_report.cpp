// Usage:  fer_eval_report [groundTruthFile]
// greedy one-to-one, IoU >= 0.35 is a TP

#include "detection/FaceDetection.h"
#include "image/ImageLoader.h"
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const std::string gtPath = (argc > 1) ? argv[1] : "data/face_detection/ground_truth.txt";
    const auto gt = fer::DetectionEvaluator::loadGroundTruth(gtPath);
    if (gt.empty()) {
        std::fprintf(stderr, "No annotations in %s\n", gtPath.c_str());
        return 1;
    }
    fer::FaceDetector detector;
    int TP = 0, FP = 0, FN = 0;
    double totalMs = 0.0, iouSum = 0.0;

    for (const auto& ann : gt) {
        const fer::Image img = fer::ImageLoader::loadBMP(ann.imagePath);
        const auto t0 = std::chrono::steady_clock::now();
        const auto dets = detector.detectFaces(img);
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        totalMs += ms;

        std::vector<bool> used(ann.boxes.size(), false);
        int tp = 0, fp = 0;
        std::string lines;
        for (const auto& d : dets) {
            double best = 0.0;
            int bestIdx = -1;
            for (size_t g = 0; g < ann.boxes.size(); ++g) {
                if (used[g]) continue;
                const double v = d.box.intersectionOverUnion(ann.boxes[g]);
                if (v > best) { best = v; bestIdx = static_cast<int>(g); }
            }
            const bool ok = best >= 0.35;
            if (ok) { used[bestIdx] = true; ++tp; iouSum += best; } else { ++fp; }
            char buf[256];
            std::snprintf(buf, sizeof buf, "    %s  box=(%d,%d,%dx%d)  conf=%.3f  llr=%.3f  roll=%+.0f  IoU=%.2f\n",
                          ok ? "TP" : "FP", d.box.x, d.box.y, d.box.width, d.box.height, d.confidence,
                          d.verifierScore, d.rollDegrees, best);
            lines += buf;
        }
        int fn = 0;
        for (bool u : used) fn += u ? 0 : 1;
        TP += tp; FP += fp; FN += fn;
        std::printf("%-52s faces=%zu  dets=%zu  TP=%d FP=%d FN=%d  (%.0f ms)\n%s", ann.imagePath.c_str(),
                    ann.boxes.size(), dets.size(), tp, fp, fn, ms, lines.c_str());
    }
    const double P = (TP + FP) ? static_cast<double>(TP) / (TP + FP) : 0.0;
    const double R = (TP + FN) ? static_cast<double>(TP) / (TP + FN) : 0.0;
    std::printf("\nTOTAL  TP=%d FP=%d FN=%d   precision=%.3f recall=%.3f F1=%.3f   mean IoU(TP)=%.3f   %.0f ms\n",
                TP, FP, FN, P, R, (P + R > 0) ? 2 * P * R / (P + R) : 0.0, TP ? iouSum / TP : 0.0, totalMs);
    return 0;
}
