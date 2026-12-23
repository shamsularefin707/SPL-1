#pragma once

#include "image/Image.h"
#include <vector>
#include <cstdint>
#include <algorithm>

namespace fer {

// (x, y) is the top-left corner, in pixels of the original image.
struct BoundingBox {
    int x{0};
    int y{0};
    int width{0};
    int height{0};
    double confidence{0.0};

    constexpr BoundingBox() = default;

    constexpr BoundingBox(int xCoord, int yCoord, int w, int h, double conf = 0.0)
        : x(xCoord), y(yCoord), width(w), height(h), confidence(conf) {}

    int right() const noexcept { return x + width; }

    int bottom() const noexcept { return y + height; }

    int area() const noexcept {
        return (width > 0 && height > 0) ? (width * height) : 0;
    }

    bool isValid() const noexcept {
        return width > 0 && height > 0;
    }

    bool contains(int px, int py) const noexcept {
        return px >= x && px < right() && py >= y && py < bottom();
    }

    BoundingBox intersection(const BoundingBox& other) const noexcept;

    double intersectionOverUnion(const BoundingBox& other) const noexcept;

    void clampToImage(int imgWidth, int imgHeight) noexcept;
};

void drawBoundingBox(Image& image, const BoundingBox& box,
                     uint8_t r = 0, uint8_t g = 255, uint8_t b = 0, int thickness = 2);

Image drawBoundingBoxes(const Image& image, const std::vector<BoundingBox>& boxes,
                        uint8_t r = 0, uint8_t g = 255, uint8_t b = 0, int thickness = 2);

// degrees: same convention as RotationFrame / DetectionResult::rollDegrees.
void drawRotatedRect(Image& image, double cx, double cy, double w, double h, double degrees,
                     uint8_t r = 0, uint8_t g = 255, uint8_t b = 0, int thickness = 2);

} // namespace fer
