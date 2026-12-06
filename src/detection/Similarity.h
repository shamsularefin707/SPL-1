#pragma once

#include "image/Image.h"
#include "FaceTemplate.h"
#include "BoundingBox.h"
#include <vector>
#include <cstdint>

namespace fer {

/**
 * @brief Integral image (Summed-Area Table) for O(1) rectangular sum, mean, and variance.
 */
struct IntegralImage {
    int width{0};
    int height{0};
    int stride{0};
    std::vector<uint64_t> sum;
    std::vector<uint64_t> sqsum;

    IntegralImage() = default;
    explicit IntegralImage(const Image& img);

    bool isValid() const noexcept { return width > 0 && height > 0 && !sum.empty(); }

    /// Returns the sum of pixel intensities in [x1, y1] to [x2, y2)
    uint64_t getRectSum(int x1, int y1, int x2, int y2) const noexcept;

    /// Returns the sum of squared pixel intensities in [x1, y1] to [x2, y2)
    uint64_t getRectSqSum(int x1, int y1, int x2, int y2) const noexcept;

    /// Returns the mean pixel intensity in [x1, y1] to [x2, y2)
    double getRectMean(int x1, int y1, int x2, int y2) const noexcept;

    /// Returns the variance of pixel intensities in [x1, y1] to [x2, y2)
    double getRectVariance(int x1, int y1, int x2, int y2) const noexcept;
};

/**
 * @brief Standalone similarity and correlation functions for face detection.
 */
class Similarity {
public:
    /**
     * @brief Computes standard Zero-mean Normalized Cross-Correlation (ZNCC) between two images.
     *
     * Invariant to global brightness offsets and contrast scaling.
     * Guaranteed to return in [-1.0, 1.0].
     *
     * Edge case handling:
     *  - If either image has zero variance (completely uniform), returns 0.0.
     *  - If dimensions mismatch, throws std::invalid_argument.
     */
    static double computeZNCC(const Image& a, const Image& b);

    /**
     * @brief Computes ZNCC correlation between the left half and horizontally flipped right half of a box.
     *
     * @param gray 1-channel grayscale image.
     * @param box Bounding box to evaluate for bilateral symmetry.
     * @return ZNCC correlation in [-1.0, 1.0]. Returns 0.0 for uniform or degenerate boxes.
     */
    static double computeMirrorSymmetry(const Image& gray, const BoundingBox& box);

    /**
     * @brief Fast masked ZNCC calculated directly from a sub-window of an image
     *        without allocating a temporary Image object.
     *
     * @param image Source image (must be 1-channel grayscale).
     * @param windowX Top-left X coordinate.
     * @param windowY Top-left Y coordinate.
     * @param tmpl FaceTemplate to correlate with.
     * @return ZNCC correlation in [-1.0, 1.0]. Returns 0.0 if uniform or out-of-bounds.
     */
    static double computeZNCCFast(const Image& image, int windowX, int windowY,
                                  const FaceTemplate& tmpl) noexcept;

    /**
     * @brief Evaluates universal anthropometric facial structural ratios (Sinha relational constraints).
     *
     * Measures whether key facial regions (eyes, nose, cheeks, mouth, forehead, chin)
     * satisfy natural biological luminance invariants (e.g. eye sockets darker than forehead/cheeks;
     * nose bridge brighter than eyes; bilateral horizontal symmetry).
     *
     * @param image Grayscale image.
     * @param windowX Window X coordinate.
     * @param windowY Window Y coordinate.
     * @param windowW Window width.
     * @param windowH Window height.
     * @param ii Optional precomputed integral image for O(1) rectangular queries.
     * @return Score in [0.0, 1.0] representing continuous structural compliance.
     */
    static double computeFacialStructureScore(const Image& image,
                                              int windowX, int windowY,
                                              int windowW, int windowH,
                                              const IntegralImage* ii = nullptr) noexcept;

    /**
     * @brief Computes the combined face similarity confidence score.
     *
     * Combined formula (kept identical; structure is counted twice — see Similarity.cpp).
     *
     * @param image Input image.
     * @param windowX Window X.
     * @param windowY Window Y.
     * @param tmpl Face template.
     * @param ii Optional precomputed integral image.
     * @param znccWeight Relative weight for ZNCC.
     * @param structWeight Relative weight for facial structure.
     * @return Confidence score in [0.0, 1.0].
     */
    static double computeFaceSimilarity(const Image& image,
                                        int windowX, int windowY,
                                        const FaceTemplate& tmpl,
                                        const IntegralImage* ii = nullptr,
                                        double znccWeight = 0.55,
                                        double structWeight = 0.45) noexcept;
};

} // namespace fer

