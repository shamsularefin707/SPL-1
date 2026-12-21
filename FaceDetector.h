#pragma once

#include "image/Image.h"
#include "BoundingBox.h"
#include "DetectionResult.h"
#include "FaceTemplate.h"
#include "ImagePyramid.h"
#include "FaceSpaceModel.h"
#include "FaceVerifier.h"
#include "Similarity.h"
#include <string>
#include <vector>

namespace fer {

/**
 * @brief Configuration parameters for the custom multi-scale FaceDetector.
 */
struct FaceDetectionConfig {
    double pyramidScaleFactor{0.92};   ///< Downsampling factor per pyramid level (0.1 - 0.99)
    int windowWidth{32};               ///< Sliding-window width in pixels
    int windowHeight{32};              ///< Sliding-window height in pixels
    int strideX{4};                    ///< Horizontal step size in pixels
    int strideY{4};                    ///< Vertical step size in pixels
    double similarityThreshold{0.58};  ///< Minimum score [0.0, 1.0] to accept a candidate (chosen on DEV only)
    double nmsThreshold{0.30};         ///< Maximum allowable IoU overlap before suppression
    int minimumFaceSize{36};           ///< Minimum detectable face dimension in original pixels
    int maximumFaceSize{1200};         ///< Maximum detectable face dimension in original pixels
    int minNeighbors{2};               ///< Minimum candidate detections in a cluster to confirm face
    bool useClusterNMS{true};          ///< Whether to use cluster-based NMS (true) or greedy NMS (false)
    bool enableSkinFilter{true};       ///< Whether to use skin chrominance validation on color images
    bool softSkinFilterOnly{false};    ///< If true, applies smooth multiplier without hard minimum ratio cutoff
    double skinRatioThreshold{0.20};   ///< Soft skin-ratio penalty threshold (0.0 - 1.0)
    double skinHardRejectRatio{0.16};  ///< Hard reject if skin ratio is below this (color images only)
    double nestedContainmentThreshold{0.70}; ///< dropNested fraction (0.70 = drops box if >=70% inside larger box)
    bool enableCenterNestedSuppression{true}; ///< Center-based nested suppression (Option 4a)
    double centerNestedAreaRatio{0.50};        ///< Maximum area ratio area(B)/area(A) to suppress B if B's center is in A
    bool enableEyePairVerification{true};      ///< Eye-pair verification on upper candidate region (Option 4b)
    double eyeMinDepth{20.0};                  ///< Nominal valley depth for full eye score
    double eyePenaltyNoMin{0.60};              ///< Multiplier floor when candidate lacks plausible eye pair
    bool enableMirrorSymmetry{true};           ///< Left/right mirror symmetry verification (Option 4c)
    double mirrorSymmetryThreshold{0.25};      ///< Minimum mirror ZNCC for unpenalized bilateral symmetry
    double mirrorSymmetryBasePenalty{0.92};    ///< Multiplier floor for asymmetric candidates
    double znccWeight{0.55};           ///< Weight of ZNCC correlation in the blended term of computeFaceSimilarity
    double structureWeight{0.45};      ///< Weight of structure in the blended term (see Similarity.cpp; structure also modulates ZNCC)

    // Weak-cluster rescue (hysteresis + multi-scale persistence).
    // A real face whose peak window score falls just under similarityThreshold (three-quarter pose,
    // hat-brim shadow, ...) still produces a large cluster of windows that persists over MANY pyramid
    // levels; texture noise does not. Such clusters are accepted only if they also pass the full
    // eye-pair check and do not overlap a detection that was already accepted (see rescueWeakFaces).
    bool enableWeakClusterRescue{true};   ///< Enable the weak-cluster rescue stage
    double weakCandidateMargin{0.10};     ///< Windows down to (similarityThreshold - margin) feed the weak pool
    int weakMinLevels{15};                ///< Min. distinct pyramid levels a weak cluster must span
    int weakMinMembers{24};               ///< Min. member windows a weak cluster must contain

    // Final face-fragment suppression (mouth / forehead / chin / neck responses of a found face).
    bool enableFragmentSuppression{true};
    double fragmentMaxAreaRatio{0.40};    ///< Fragment must be <= this fraction of the face's area
                                          ///< (0.35 in v2; 0.40 chosen with the stress set, see docs)
    double fragmentVerticalMargin{0.60};  ///< Zone extends this x face height above and below

    // In-plane rotation (head roll) tolerance: each default template is also scanned rotated by
    // +/- templateRotationDegrees. 0 disables the rotated copies.
    double templateRotationDegrees{10.0};
    double rotatedTemplateGate{0.35};     ///< Rotated templates tried only where upright score >= this
                                          ///< (0.35-0.40 give output identical to scanning every
                                          ///< window with every rotated template, at ~40% of the cost)

    // Face-space (eigenface) verification stage — see FaceSpaceModel.h.
    bool enableFaceSpaceVerification{true};              ///< Rescore windows by face-space likelihood
    std::string faceSpaceModelPath{"models/face_space.bin"}; ///< Trained by fer_train_face_space
    double faceSpaceGoodDistance{1.0};    ///< d/D at or below this: no penalty (chosen on DEV)
    double faceSpaceMaxDistance{1.2};     ///< d/D at or above this: window rejected (chosen on DEV);
                                          ///< linear confidence ramp in between. Held-out real
                                          ///< FER faces: median d/D ~0.94, p95 ~1.75.
                                          ///< (Used only when the two-class verifier is unavailable.)

    // ---------------- v3 additions (roll invariance, two-class verifier) ----------------

    // Roll (in-plane head tilt) invariance by scanning ROTATED COPIES of the image.
    // Each copy is scanned with the upright pipeline (which already tolerates +/-10 degrees via
    // the rotated template bank), so {0, -20, +20} covers tilts from -30 to +30 degrees.
    std::vector<double> rollAngles{0.0, -20.0, 20.0};
    double rotatedValidFraction{0.95};    ///< Window must lie >= this fraction inside the real photo
    double rotatedPyramidScaleFactor{0.92}; ///< Pyramid factor used in rotated views
    double rollPreferenceMargin{0.15};    ///< A rotated-view box replaces an overlapping upright
                                          ///< box of the same face if its LLR is this much higher

    // Large photos are scanned at a reduced working resolution (the longer side is scaled down
    // to this many pixels) and boxes are mapped back. Faces smaller than
    // minimumFaceSize * (original / working) cannot be found in such photos. 0 = never downscale.
    int maxWorkingDimension{800};

    // Two-class (face vs non-face) eigenspace verifier — see FaceVerifier.h.
    bool enableTwoClassVerification{true};
    std::string nonFaceModelPath{"models/nonface_space.bin"};
    double llrAcceptThreshold{0.25};      ///< Upright-view detection must reach this LLR (chosen on DEV)
    double llrAcceptThresholdRotated{0.50}; ///< Rotated-view detection must reach this LLR (chosen on DEV):
                                          ///< rotated views are extra hypotheses, so they need
                                          ///< stronger face evidence than the upright view
    // Output box convention. Stage 1 finds a SQUARE window framed like the 32x32 template
    // (eyebrows to chin); face boxes are conventionally drawn hairline-to-chin, i.e. taller.
    // Measured median ratio on the dev set: ground-truth width 1.1 x window, height 1.45 x
    // window, centre 0.045 x window higher. A milder correction is used (dev F1 0.857 -> 0.905,
    // mean IoU 0.585 -> 0.69). Set all three to 1, 1, 0 to get the raw square window.
    double outputBoxWidthScale{1.05};
    double outputBoxHeightScale{1.30};
    double outputBoxShiftUp{0.04};        ///< Upward shift of the box centre, in window widths
};

/**
 * @brief From-scratch multi-scale Face Detector for Facial Expression Recognition.
 *
 * Upright pipeline (detectUpright, one "view" of the image):
 *   Grayscale -> Image Pyramid -> Sliding Window -> ZNCC + Sinha structure (stage 1)
 *   -> skin filter -> face-space ramp (stage 2) -> cluster NMS -> nested / eye-pair /
 *   symmetry checks -> weak-cluster rescue -> face-fragment suppression.
 *
 * v3 orchestration (detectFaces):
 *   1. scale large photos to maxWorkingDimension;
 *   2. run the upright pipeline on the image and on copies rotated by rollAngles (+/-20);
 *   3. two-class eigenspace verification (FaceVerifier): upright boxes need
 *      LLR >= llrAcceptThreshold, rotated-view boxes need LLR >= llrAcceptThresholdRotated and
 *      are kept only where the upright view found nothing (or clearly explain the same face
 *      better as a tilted one);
 *   4. convert each square window into a face-shaped box (outputBox*), map it back to the
 *      original image, and record the roll angle for the upright face crop.
 */
class FaceDetector {
public:
    /// Constructs a FaceDetector with default or specified configuration.
    explicit FaceDetector(const FaceDetectionConfig& config = FaceDetectionConfig());

    /// Returns the current configuration.
    const FaceDetectionConfig& config() const noexcept { return config_; }

    /// Sets/updates configuration parameters.
    void setConfig(const FaceDetectionConfig& config) {
        if (config.faceSpaceModelPath != config_.faceSpaceModelPath ||
            config.nonFaceModelPath != config_.nonFaceModelPath) {
            faceSpace_ = FaceSpaceModel();
            verifier_ = FaceVerifier();
            faceSpaceLoadAttempted_ = false;
        }
        config_ = config;
    }

    /// True if the two-class verifier is enabled AND both of its models are loaded.
    bool twoClassActive();

    /// True if the face-space verification stage is enabled AND its model is loaded.
    bool faceSpaceActive();

    /// Clears custom templates and restores default anthropometric templates.
    void resetTemplates();

    /**
     * @brief Detects all human face regions in an image.
     *
     * Supports single-face, multiple-face, and negative (non-face) images.
     *
     * @param image Input image (color or grayscale).
     * @return Collection of detected face results with bounding boxes and confidence scores.
     */
    std::vector<DetectionResult> detectFaces(const Image& image);

private:
    FaceDetectionConfig config_;
    std::vector<FaceTemplate> templates_;
    size_t numUprightTemplates_{0};       ///< templates_[0..n) upright; the rest are rotated copies
    FaceSpaceModel faceSpace_;            ///< Loaded from config_.faceSpaceModelPath when enabled
    FaceVerifier verifier_;               ///< Face + non-face models (two-class verification)
    bool faceSpaceLoadAttempted_{false};

    /**
     * @brief The upright detection pipeline (stage 1 -> skin -> verifier -> NMS -> eye/symmetry
     *        checks -> weak rescue -> fragment suppression) on ONE view of the image.
     *
     * @param color      Colour (or grayscale) view, used only by the skin filter.
     * @param gray       Grayscale view that is scanned.
     * @param useSkin    Whether the skin filter applies to this photo.
     * @param validMask  Integral image of the valid-pixel mask of a rotated view (nullptr = all valid).
     * @param minFace    Minimum face size in THIS view's pixels.
     * @param maxFace    Maximum face size in THIS view's pixels.
     * @return Detections in this view's coordinates.
     */
    std::vector<DetectionResult> detectUpright(const Image& color, const Image& gray, bool useSkin,
                                               const IntegralImage* validMask, int minFace, int maxFace);

    /// Loads the face-space model once (lazily); prints a warning and disables the stage
    /// if the model file is missing or corrupt.
    void ensureFaceSpaceModel();

    /// Confidence multiplier in [0, 1] for a face-space distance d/D (0 = reject).
    double faceSpaceMultiplier(double normalizedDistance) const noexcept;

    /**
     * @brief Verifies whether candidate bounding box contains a plausible eye-pair (Option 4b).
     */
    double verifyEyePair(const Image& gray, const BoundingBox& box) const;

    /**
     * @brief Bilateral-symmetry confidence multiplier (Option 4c) for a candidate box.
     */
    double mirrorSymmetryMultiplier(const Image& gray, const BoundingBox& box) const;

    /**
     * @brief Weak-cluster rescue: adds faces whose peak score is below similarityThreshold but whose
     *        evidence persists across many pyramid levels and passes the full eye-pair check.
     *
     * @param gray     Single-channel grayscale image.
     * @param weakPool All candidates scoring >= (similarityThreshold - weakCandidateMargin).
     * @param accepted Already verified detections; rescued faces are appended (never modified/removed).
     * @param totalPyramidLevels Number of levels in the image pyramid that was scanned. Used to scale
     *        the persistence requirement down for large/close-up faces: such faces are only ever
     *        found near the tail of the pyramid (few levels remain before it terminates), so a fixed
     *        absolute level/member count that works for near-native-scale faces is geometrically
     *        unreachable for them and would silently reject every genuine large-face rescue.
     */
    void rescueWeakFaces(const Image& gray, std::vector<DetectionResult> weakPool,
                         std::vector<DetectionResult>& accepted, int totalPyramidLevels) const;
};

} // namespace fer
