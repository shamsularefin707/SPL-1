#pragma once

#include "image/Image.h"
#include "BoundingBox.h"
#include "DetectionResult.h"
#include "FaceDetector.h"
#include <vector>

namespace fer {

/**
 * @brief Represents an extracted and normalized face region associated with its detection result.
 */
struct ExtractedFace {
    DetectionResult detection;
    Image normalizedFace; ///< Guaranteed 132 x 132 x 1 normalized grayscale face image
};

/**
 * @brief Crops a bounding box from a source image, expands by an optional fractional margin,
 *        and normalizes it into a canonical 132 x 132 single-channel image for FER / Eigenfaces.
 *
 * Pipeline:
 *   1. Expand box by margin (dw = round(w * margin), dh = round(h * margin)).
 *   2. Clamp crop coordinates to [0, source.width()) x [0, source.height()).
 *   3. If cropped region is empty or invalid, returns a blank 132 x 132 x 1 image.
 *   4. Crop sub-image and convert to grayscale using toGrayscale().
 *   5. Resize to 132 x 132 using bilinear interpolation.
 *   6. Percentile contrast stretching (paper Eq. 3).
 *   7. Histogram equalization.
 *
 * Guaranteed to always return a valid 132 x 132 x 1 Image.
 *
 * @param source Source image (color or grayscale).
 * @param box Face bounding box to extract.
 * @param margin Fractional margin expansion around the box (default: 0.0).
 * @return Normalized 132 x 132 x 1 face Image.
 */
Image extractNormalizedFace(const Image& source, const BoundingBox& box, double margin = 0.0);

/**
 * @brief Cuts a detected face out of the photo as an UPRIGHT square crop (colour kept).
 *
 * v3: the detector can find tilted faces (DetectionResult::rollDegrees != 0). Cropping the
 * axis-aligned box of a tilted face would hand the expression recogniser a tilted face, while
 * every FER2013 training face is upright. This function samples the rotated square that is
 * aligned with the face instead (fer::sampleRotatedRect), so the recogniser always sees an
 * upright face.
 *
 * Crop geometry: a square centred on the face, side = faceWidth * (1 + 2 * margin) — FER2013
 * crops are square and roughly as wide as the face. For an upright detection this is the same
 * region the v2 code cropped (the square window plus margin).
 *
 * @param source Photo (any channel count; channels are preserved).
 * @param det    Detection (box centre, faceWidth, rollDegrees are used).
 * @param margin Fractional margin on each side.
 * @return Upright crop, at the face's own resolution (side rounded to whole pixels, >= 1).
 */
Image cropUprightFace(const Image& source, const DetectionResult& det, double margin = 0.0);

/**
 * @brief v4: upright crop in the face's own frame, framed like a FER-2013 image.
 *
 * FER-2013 faces are square, fill the frame from mid-forehead to just below the chin, and
 * the mouth sits about 3/4 of the way down. The detector's face box is centred a little
 * higher (hairline to chin), so the expression crop is:
 *
 *   side   = scale * faceWidth
 *   centre = faceCentre + R(roll) * (shiftX * faceWidth, shiftY * faceWidth)
 *
 * (shiftY > 0 moves the crop DOWN the face, R(roll) turns "down the face" into image
 * coordinates for a tilted head.) ExpressionRecognizer averages a small grid of these crops
 * (scale 1.10/1.25/1.40, shiftX -0.04/0/+0.04, shiftY 0/0.05/0.10), so no single guess of
 * the framing decides the answer.
 *
 * The crop is sampled at most 96 x 96 (twice the 48x48 model input) so the final bilinear
 * 2:1 reduction averages pixels instead of skipping them (less aliasing on big faces).
 */
Image cropFaceForExpression(const Image& source, const DetectionResult& det,
                            double scale, double shiftX, double shiftY);

/**
 * @brief Upright crop (cropUprightFace) followed by the paper's normalisation
 *        (grayscale -> 132x132 -> percentile contrast stretch -> histogram equalisation).
 */
Image extractNormalizedFace(const Image& source, const DetectionResult& det, double margin = 0.0);

/**
 * @brief Detects all faces in an image and extracts normalized 132 x 132 x 1 face images for each detection.
 *
 * Runs FaceDetector::detectFaces on the input image (which keeps color for skin filtering if available),
 * then extracts an UPRIGHT crop (tilted faces are rotated back) and normalizes it.
 *
 * @param detector FaceDetector instance.
 * @param image Input image (color or grayscale).
 * @param margin Optional fractional margin expansion for face extraction (default: 0.0).
 * @return Vector of ExtractedFace pairs containing DetectionResult and normalized face Image.
 */
std::vector<ExtractedFace> extractAllFaces(FaceDetector& detector, const Image& image, double margin = 0.0);

} // namespace fer
