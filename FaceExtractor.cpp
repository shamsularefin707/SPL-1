#include "FaceExtractor.h"
#include "image/Grayscale.h"
#include "image/Resize.h"
#include "image/Contrast.h"
#include "image/Histogram.h"
#include "image/Normalization.h"
#include "image/Rotate.h"
#include <cmath>
#include <algorithm>

namespace fer {

Image extractNormalizedFace(const Image& source, const BoundingBox& box, double margin) {
    if (!source.isValid() || box.width <= 0 || box.height <= 0) {
        return Image(FER_TARGET_WIDTH, FER_TARGET_HEIGHT, 1, 0);
    }

    double m = std::max(0.0, margin);
    int dw = static_cast<int>(std::round(box.width * m));
    int dh = static_cast<int>(std::round(box.height * m));

    int x1 = std::max(0, box.x - dw);
    int y1 = std::max(0, box.y - dh);
    int x2 = std::min(source.width(), box.right() + dw);
    int y2 = std::min(source.height(), box.bottom() + dh);

    int cropW = x2 - x1;
    int cropH = y2 - y1;

    if (cropW <= 0 || cropH <= 0) {
        return Image(FER_TARGET_WIDTH, FER_TARGET_HEIGHT, 1, 0);
    }

    // Crop sub-image from source
    Image cropped(cropW, cropH, source.channels());
    for (int y = 0; y < cropH; ++y) {
        for (int x = 0; x < cropW; ++x) {
            for (int c = 0; c < source.channels(); ++c) {
                cropped.setPixelFast(x, y, c, source.getPixelFast(x1 + x, y1 + y, c));
            }
        }
    }

    // Pipeline: Grayscale -> Resize (132x132) -> Percentile Contrast Stretch -> Equalize Histogram
    return preprocessForFER(cropped);
}

Image cropUprightFace(const Image& source, const DetectionResult& det, double margin) {
    if (!source.isValid() || det.box.width <= 0 || det.box.height <= 0) {
        return Image(1, 1, std::max(1, source.channels()), 0);
    }
    const double m = std::max(0.0, margin);
    const double faceW = (det.faceWidth > 0) ? det.faceWidth : det.box.width;
    const double side = faceW * (1.0 + 2.0 * m);
    const double cx = det.faceCenterX();   // v4: unclamped centre
    const double cy = det.faceCenterY();
    const int out = std::max(1, static_cast<int>(std::lround(side)));
    // Samples the square aligned with the face (roll 0 -> an ordinary axis-aligned crop).
    return sampleRotatedRect(source, cx - 0.5, cy - 0.5, side, side, det.rollDegrees, out, out);
}

Image cropFaceForExpression(const Image& source, const DetectionResult& det,
                            double scale, double shiftX, double shiftY) {
    if (!source.isValid() || det.box.width <= 0 || det.box.height <= 0) {
        return Image(1, 1, std::max(1, source.channels()), 0);
    }
    const double faceW = (det.faceWidth > 0) ? det.faceWidth : det.box.width;
    const double side = std::max(1.0, scale * faceW);
    const double t = det.rollDegrees * 3.14159265358979323846 / 180.0;
    const double c = std::cos(t), s = std::sin(t);
    const double ox = shiftX * faceW, oy = shiftY * faceW;       // offset in the face's frame
    const double cx = det.faceCenterX() + c * ox - s * oy;        // R(roll) * offset
    const double cy = det.faceCenterY() + s * ox + c * oy;
    const int out = std::max(1, std::min(96, static_cast<int>(std::lround(side))));
    return sampleRotatedRect(source, cx - 0.5, cy - 0.5, side, side, det.rollDegrees, out, out);
}

Image extractNormalizedFace(const Image& source, const DetectionResult& det, double margin) {
    if (!source.isValid() || det.box.width <= 0 || det.box.height <= 0) {
        return Image(FER_TARGET_WIDTH, FER_TARGET_HEIGHT, 1, 0);
    }
    return preprocessForFER(cropUprightFace(source, det, margin));
}

std::vector<ExtractedFace> extractAllFaces(FaceDetector& detector, const Image& image, double margin) {
    std::vector<DetectionResult> detections = detector.detectFaces(image);
    std::vector<ExtractedFace> extracted;
    extracted.reserve(detections.size());

    for (const auto& det : detections) {
        Image face = extractNormalizedFace(image, det, margin);
        extracted.push_back({det, std::move(face)});
    }

    return extracted;
}

} // namespace fer
