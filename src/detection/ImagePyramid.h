#pragma once

#include "image/Image.h"
#include "BoundingBox.h"
#include <vector>
#include <cmath>

namespace fer {

struct PyramidLevel {
    Image image;
    double scaleX{1.0};      // scaledWidth / originalWidth
    double scaleY{1.0};      // scaledHeight / originalHeight
    double nominalScale{1.0};
    int originalWidth{0};
    int originalHeight{0};
    int levelIndex{0};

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

class ImagePyramid {
public:
    ImagePyramid() = default;

    static ImagePyramid create(const Image& baseImage,
                               double scaleFactor = 0.85,
                               int minWidth = 32,
                               int minHeight = 32);

    size_t numLevels() const noexcept { return levels_.size(); }

    const PyramidLevel& getLevel(size_t index) const;

    const std::vector<PyramidLevel>& levels() const noexcept { return levels_; }

    bool empty() const noexcept { return levels_.empty(); }

private:
    std::vector<PyramidLevel> levels_;
};

} // namespace fer
