#include "ImagePyramid.h"
#include "image/Resize.h"
#include <stdexcept>
#include <sstream>

namespace fer {

ImagePyramid ImagePyramid::create(const Image& baseImage,
                                   double scaleFactor,
                                   int minWidth,
                                   int minHeight) {
    if (!baseImage.isValid()) {
        throw std::invalid_argument("ImagePyramid: Input image is empty or invalid.");
    }
    if (scaleFactor <= 0.1 || scaleFactor >= 0.99) {
        throw std::invalid_argument("ImagePyramid: Scale factor must be strictly between 0.1 and 0.99 (received " +
                                     std::to_string(scaleFactor) + ").");
    }
    if (minWidth <= 0 || minHeight <= 0) {
        throw std::invalid_argument("ImagePyramid: Minimum dimensions must be positive.");
    }

    ImagePyramid pyramid;
    int origW = baseImage.width();
    int origH = baseImage.height();

    if (origW < minWidth || origH < minHeight) {
        // Image is already smaller than minimum dimensions
        return pyramid;
    }

    // Level 0: Original image at scale 1.0
    PyramidLevel level0;
    level0.image = baseImage;
    level0.scaleX = 1.0;
    level0.scaleY = 1.0;
    level0.nominalScale = 1.0;
    level0.originalWidth = origW;
    level0.originalHeight = origH;
    level0.levelIndex = 0;
    pyramid.levels_.push_back(std::move(level0));

    double currentScale = scaleFactor;
    int levelIdx = 1;

    while (true) {
        int nextW = static_cast<int>(std::round(origW * currentScale));
        int nextH = static_cast<int>(std::round(origH * currentScale));

        if (nextW < minWidth || nextH < minHeight) {
            break;
        }

        // Downsample sequentially from the previous level for smooth antialiasing
        const Image& srcImage = pyramid.levels_.back().image;
        Image scaledImage = resize(srcImage, nextW, nextH, InterpolationMethod::BILINEAR);

        PyramidLevel nextLevel;
        nextLevel.image = std::move(scaledImage);
        nextLevel.scaleX = static_cast<double>(nextW) / static_cast<double>(origW);
        nextLevel.scaleY = static_cast<double>(nextH) / static_cast<double>(origH);
        nextLevel.nominalScale = currentScale;
        nextLevel.originalWidth = origW;
        nextLevel.originalHeight = origH;
        nextLevel.levelIndex = levelIdx;

        pyramid.levels_.push_back(std::move(nextLevel));

        currentScale *= scaleFactor;
        levelIdx++;
    }

    return pyramid;
}

const PyramidLevel& ImagePyramid::getLevel(size_t index) const {
    if (index >= levels_.size()) {
        std::ostringstream oss;
        oss << "ImagePyramid: Index " << index << " out of bounds (levels count: "
            << levels_.size() << ").";
        throw std::out_of_range(oss.str());
    }
    return levels_[index];
}

} // namespace fer
