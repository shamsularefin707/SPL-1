#pragma once

#include "image/Image.h"
#include "BoundingBox.h"
#include <vector>
#include <cmath>

namespace fer {

/**
 * @brief Represents a single downscaled scale level within the Image Pyramid.
 */
struct PyramidLevel {
    Image image;
    double scaleX{1.0};      ///< scaledWidth / originalWidth
    double scaleY{1.0};      ///< scaledHeight / originalHeight
    double nominalScale{1.0};///< Target mathematical scale factor S^i
    int originalWidth{0};
    int originalHeight{0};
    int levelIndex{0};

    /**
     * @brief Maps a bounding box detected at this pyramid level back into original image coordinates.
     */
    BoundingBox mapToOriginal(const BoundingBox& scaledBox) const noexcept {
        int origX = static_cast<int>(std::round(scaledBox.x / scaleX));
        int origY = static_cast<int>(std::round(scaledBox.y / scaleY));
        int origW = static_cast<int>(std::round(scaledBox.width / scaleX));
        int origH = static_cast<int>(std::round(scaledBox.height / scaleY));

        BoundingBox origBox(origX, origY, origW, origH, scaledBox.confidence);
        origBox.clampToImage(originalWidth, originalHeight);
        return origBox;
    }
};

/**
 * @brief Multi-scale continuous image pyramid for scale-invariant face detection.
 *
 * Sequentially downsamples a grayscale image using bilinear interpolation
 * until the minimum window dimension is reached.
 */
class ImagePyramid {
public:
    ImagePyramid() = default;

    /**
     * @brief Constructs an ImagePyramid from a grayscale source image.
     *
     * @param baseImage Single-channel grayscale image.
     * @param scaleFactor Geometric downsampling factor (e.g., 0.85). Must be in (0.1, 0.99).
     * @param minWidth Minimum allowable width before halting downscaling.
     * @param minHeight Minimum allowable height before halting downscaling.
     * @return Generated ImagePyramid containing all valid levels.
     */
    static ImagePyramid create(const Image& baseImage,
                               double scaleFactor = 0.85,
                               int minWidth = 32,
                               int minHeight = 32);

    /// Returns the number of pyramid levels.
    size_t numLevels() const noexcept { return levels_.size(); }

    /// Returns a specific pyramid level.
    const PyramidLevel& getLevel(size_t index) const;

    /// Returns all pyramid levels.
    const std::vector<PyramidLevel>& levels() const noexcept { return levels_; }

    /// Checks if pyramid has levels.
    bool empty() const noexcept { return levels_.empty(); }

private:
    std::vector<PyramidLevel> levels_;
};

} // namespace fer
