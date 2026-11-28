#include "BoundingBox.h"
#include <cmath>
#include <algorithm>

namespace fer {

BoundingBox BoundingBox::intersection(const BoundingBox& other) const noexcept {
    int ix = std::max(x, other.x);
    int iy = std::max(y, other.y);
    int ir = std::min(right(), other.right());
    int ib = std::min(bottom(), other.bottom());

    int iw = std::max(0, ir - ix);
    int ih = std::max(0, ib - iy);

    return BoundingBox(ix, iy, iw, ih, 0.0);
}

double BoundingBox::intersectionOverUnion(const BoundingBox& other) const noexcept {
    int interArea = intersection(other).area();
    int unionArea = area() + other.area() - interArea;

    if (unionArea <= 0) {
        return 0.0;
    }
    return static_cast<double>(interArea) / static_cast<double>(unionArea);
}

void BoundingBox::clampToImage(int imgWidth, int imgHeight) noexcept {
    if (imgWidth <= 0 || imgHeight <= 0) {
        x = y = width = height = 0;
        return;
    }

    int cx1 = std::clamp(x, 0, imgWidth);
    int cy1 = std::clamp(y, 0, imgHeight);
    int cx2 = std::clamp(right(), 0, imgWidth);
    int cy2 = std::clamp(bottom(), 0, imgHeight);

    x = cx1;
    y = cy1;
    width = std::max(0, cx2 - cx1);
    height = std::max(0, cy2 - cy1);
}

void drawBoundingBox(Image& image, const BoundingBox& box,
                     uint8_t r, uint8_t g, uint8_t b, int thickness) {
    if (!image.isValid() || !box.isValid() || thickness <= 0) {
        return;
    }

    int imgW = image.width();
    int imgH = image.height();
    int channels = image.channels();

    int bx = box.x;
    int by = box.y;
    int bw = box.width;
    int bh = box.height;

    // Helper lambda to draw a pixel safely
    auto setCol = [&](int px, int py) {
        if (px >= 0 && px < imgW && py >= 0 && py < imgH) {
            if (channels == 1) {
                uint8_t gray = static_cast<uint8_t>((static_cast<uint32_t>(r) + g + b) / 3);
                image.setPixelFast(px, py, 0, gray);
            } else if (channels >= 3) {
                image.setPixelFast(px, py, 0, r);
                image.setPixelFast(px, py, 1, g);
                image.setPixelFast(px, py, 2, b);
            }
        }
    };

    // Draw top and bottom horizontal lines
    for (int t = 0; t < thickness; ++t) {
        int topY = by + t;
        int botY = by + bh - 1 - t;
        for (int x = bx; x < bx + bw; ++x) {
            setCol(x, topY);
            setCol(x, botY);
        }
    }

    // Draw left and right vertical lines
    for (int t = 0; t < thickness; ++t) {
        int leftX = bx + t;
        int rightX = bx + bw - 1 - t;
        for (int y = by; y < by + bh; ++y) {
            setCol(leftX, y);
            setCol(rightX, y);
        }
    }
}

Image drawBoundingBoxes(const Image& image, const std::vector<BoundingBox>& boxes,
                        uint8_t r, uint8_t g, uint8_t b, int thickness) {
    if (!image.isValid()) {
        return image;
    }

    int width = image.width();
    int height = image.height();
    int channels = image.channels();

    Image annotated;
    if (channels == 1) {
        // Promote 1-channel grayscale to 3-channel RGB for vivid colored box rendering
        annotated = Image(width, height, 3);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                uint8_t gval = image.getPixelFast(x, y, 0);
                annotated.setPixelFast(x, y, 0, gval);
                annotated.setPixelFast(x, y, 1, gval);
                annotated.setPixelFast(x, y, 2, gval);
            }
        }
    } else {
        annotated = image; // Copy existing 3/4-channel image
    }

    for (const auto& box : boxes) {
        drawBoundingBox(annotated, box, r, g, b, thickness);
    }

    return annotated;
}

void drawRotatedRect(Image& image, double cx, double cy, double w, double h, double degrees,
                     uint8_t r, uint8_t g, uint8_t b, int thickness) {
    if (!image.isValid() || w <= 0.0 || h <= 0.0 || thickness <= 0) {
        return;
    }
    const double rad = degrees * 3.14159265358979323846 / 180.0;
    const double c = std::cos(rad), s = std::sin(rad);
    // Corners in the rectangle's own frame, then rotated: p = centre + R(theta) * (dx, dy).
    const double dx[4] = {-0.5 * w, 0.5 * w, 0.5 * w, -0.5 * w};
    const double dy[4] = {-0.5 * h, -0.5 * h, 0.5 * h, 0.5 * h};
    double px[4], py[4];
    for (int i = 0; i < 4; ++i) {
        px[i] = cx + c * dx[i] - s * dy[i];
        py[i] = cy + s * dx[i] + c * dy[i];
    }
    const int channels = image.channels();
    auto stamp = [&](int x0, int y0) {
        for (int ty = 0; ty < thickness; ++ty) {
            for (int tx = 0; tx < thickness; ++tx) {
                const int x = x0 + tx - thickness / 2;
                const int y = y0 + ty - thickness / 2;
                if (x < 0 || y < 0 || x >= image.width() || y >= image.height()) continue;
                if (channels == 1) {
                    image.setPixelFast(x, y, 0, static_cast<uint8_t>((static_cast<uint32_t>(r) + g + b) / 3));
                } else {
                    image.setPixelFast(x, y, 0, r);
                    image.setPixelFast(x, y, 1, g);
                    image.setPixelFast(x, y, 2, b);
                }
            }
        }
    };
    for (int i = 0; i < 4; ++i) {
        const int j = (i + 1) % 4;
        const double len = std::hypot(px[j] - px[i], py[j] - py[i]);
        const int steps = std::max(1, static_cast<int>(std::ceil(len)));
        for (int k = 0; k <= steps; ++k) {
            const double t = static_cast<double>(k) / steps;
            stamp(static_cast<int>(std::lround(px[i] + t * (px[j] - px[i]))),
                  static_cast<int>(std::lround(py[i] + t * (py[j] - py[i]))));
        }
    }
}

} // namespace fer
