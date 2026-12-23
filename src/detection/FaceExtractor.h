#pragma once

#include "image/Image.h"
#include "BoundingBox.h"
#include "DetectionResult.h"
#include "FaceDetector.h"
#include <vector>

namespace fer {

struct ExtractedFace {
    DetectionResult detection;
    Image normalizedFace;
};

Image extractNormalizedFace(const Image& source, const BoundingBox& box, double margin = 0.0);

// Square centred on the face, side = faceWidth * (1 + 2 * margin).
Image cropUprightFace(const Image& source, const DetectionResult& det, double margin = 0.0);

// side   = scale * faceWidth
// centre = faceCentre + R(roll) * (shiftX * faceWidth, shiftY * faceWidth)
Image cropFaceForExpression(const Image& source, const DetectionResult& det,
                            double scale, double shiftX, double shiftY);

Image extractNormalizedFace(const Image& source, const DetectionResult& det, double margin = 0.0);

std::vector<ExtractedFace> extractAllFaces(FaceDetector& detector, const Image& image, double margin = 0.0);

} // namespace fer
