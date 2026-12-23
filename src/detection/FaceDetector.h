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

struct FaceDetectionConfig {
    double pyramidScaleFactor{0.92};   // Downsampling factor per pyramid level (0.1 - 0.99)
    int windowWidth{32};
    int windowHeight{32};
    int strideX{4};
    int strideY{4};
    double similarityThreshold{0.58};  // Minimum score [0.0, 1.0] to accept a candidate
    double nmsThreshold{0.30};
    int minimumFaceSize{36};
    int maximumFaceSize{1200};
    int minNeighbors{2};               // Minimum candidate detections in a cluster to confirm face
    bool useClusterNMS{true};
    bool enableSkinFilter{true};
    bool softSkinFilterOnly{false};    // If true, applies smooth multiplier without hard minimum ratio cutoff
    double skinRatioThreshold{0.20};   // Soft skin-ratio penalty threshold (0.0 - 1.0)
    double skinHardRejectRatio{0.16};  // Hard reject if skin ratio is below this (color images only)
    double nestedContainmentThreshold{0.70}; // dropNested fraction (0.70 = drops box if >=70% inside larger box)
    bool enableCenterNestedSuppression{true};
    double centerNestedAreaRatio{0.50};        // Maximum area ratio area(B)/area(A) to suppress B if B's center is in A
    bool enableEyePairVerification{true};
    double eyeMinDepth{20.0};                  // Nominal valley depth for full eye score
    double eyePenaltyNoMin{0.60};              // Multiplier floor when candidate lacks plausible eye pair
    bool enableMirrorSymmetry{true};
    double mirrorSymmetryThreshold{0.25};      // Minimum mirror ZNCC for unpenalized bilateral symmetry
    double mirrorSymmetryBasePenalty{0.92};    // Multiplier floor for asymmetric candidates
    double znccWeight{0.55};           // Weight of ZNCC correlation in the blended term of computeFaceSimilarity
    double structureWeight{0.45};      // Weight of structure in the blended term

    // Weak-cluster rescue
    bool enableWeakClusterRescue{true};
    double weakCandidateMargin{0.10};     // Windows down to (similarityThreshold - margin) feed the weak pool
    int weakMinLevels{15};                // Min. distinct pyramid levels a weak cluster must span
    int weakMinMembers{24};               // Min. member windows a weak cluster must contain

    bool enableFragmentSuppression{true};
    double fragmentMaxAreaRatio{0.40};    // Fragment must be <= this fraction of the face's area
    double fragmentVerticalMargin{0.60};  // Zone extends this x face height above and below

    // Each default template is also scanned rotated by +/- templateRotationDegrees. 0 disables.
    double templateRotationDegrees{10.0};
    double rotatedTemplateGate{0.35};     // Rotated templates tried only where upright score >= this

    bool enableFaceSpaceVerification{true};
    std::string faceSpaceModelPath{"models/face_space.bin"}; // Trained by fer_train_face_space
    double faceSpaceGoodDistance{1.0};    // d/D at or below this: no penalty
    double faceSpaceMaxDistance{1.2};     // d/D at or above this: window rejected

    // {0, -20, +20} covers tilts from -30 to +30 degrees.
    std::vector<double> rollAngles{0.0, -20.0, 20.0};
    double rotatedValidFraction{0.95};    // Window must lie >= this fraction inside the real photo
    double rotatedPyramidScaleFactor{0.92}; // Pyramid factor used in rotated views
    double rollPreferenceMargin{0.15};    // Rotated-view box replaces an overlapping upright box if its LLR is this much higher

    // 0 = never downscale.
    int maxWorkingDimension{800};

    bool enableTwoClassVerification{true};
    std::string nonFaceModelPath{"models/nonface_space.bin"};
    double llrAcceptThreshold{0.25};      // Upright-view detection must reach this LLR
    double llrAcceptThresholdRotated{0.50}; // Rotated-view detection must reach this LLR
    // Set all three to 1, 1, 0 to get the raw square window.
    double outputBoxWidthScale{1.05};
    double outputBoxHeightScale{1.30};
    double outputBoxShiftUp{0.04};
};

class FaceDetector {
public:
    explicit FaceDetector(const FaceDetectionConfig& config = FaceDetectionConfig());

    const FaceDetectionConfig& config() const noexcept { return config_; }

    void setConfig(const FaceDetectionConfig& config) {
        if (config.faceSpaceModelPath != config_.faceSpaceModelPath ||
            config.nonFaceModelPath != config_.nonFaceModelPath) {
            faceSpace_ = FaceSpaceModel();
            verifier_ = FaceVerifier();
            faceSpaceLoadAttempted_ = false;
        }
        config_ = config;
    }

    bool twoClassActive();

    bool faceSpaceActive();

    void resetTemplates();

    std::vector<DetectionResult> detectFaces(const Image& image);

private:
    FaceDetectionConfig config_;
    std::vector<FaceTemplate> templates_;
    size_t numUprightTemplates_{0};
    FaceSpaceModel faceSpace_;
    FaceVerifier verifier_;
    bool faceSpaceLoadAttempted_{false};

    std::vector<DetectionResult> detectUpright(const Image& color, const Image& gray, bool useSkin,
                                               const IntegralImage* validMask, int minFace, int maxFace);

    void ensureFaceSpaceModel();

    double faceSpaceMultiplier(double normalizedDistance) const noexcept;

    double verifyEyePair(const Image& gray, const BoundingBox& box) const;

    double mirrorSymmetryMultiplier(const Image& gray, const BoundingBox& box) const;

    void rescueWeakFaces(const Image& gray, std::vector<DetectionResult> weakPool,
                         std::vector<DetectionResult>& accepted, int totalPyramidLevels) const;
};

} // namespace fer
