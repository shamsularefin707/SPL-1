#pragma once

#include "image/Image.h"
#include <vector>
#include <cstdint>
#include <algorithm>

namespace fer {

/**
 * @brief Represents a 2D rectangular bounding box for a detected face region.
 *
 * Coordinates (x, y) refer to the top-left corner of the face region in pixel
 * coordinates of the original image.
 */
struct BoundingBox {
    int x{0};
    int y{0};
    int width{0};
    int height{0};
    double confidence{0.0};

    /// Default constructor creating an empty invalid bounding box.
    constexpr BoundingBox() = default;

    /// Parameterized constructor.
    constexpr BoundingBox(int xCoord, int yCoord, int w, int h, double conf = 0.0)
        : x(xCoord), y(yCoord), width(w), height(h), confidence(conf) {}

    /// Returns right boundary (x + width).
    int right() const noexcept { return x + width; }

    /// Returns bottom boundary (y + height).
    int bottom() const noexcept { return y + height; }

    /// Returns area in pixels (width * height). Returns 0 if invalid.
    int area() const noexcept {
        return (width > 0 && height > 0) ? (width * height) : 0;
    }

    /// Checks if dimensions are positive.
    bool isValid() const noexcept {
        return width > 0 && height > 0;
    }

    /// Checks if a point (px, py) is inside the bounding box.
    bool contains(int px, int py) const noexcept {
        return px >= x && px < right() && py >= y && py < bottom();
    }

    /// Computes the intersection bounding box with another box.
    BoundingBox intersection(const BoundingBox& other) const noexcept;

    /// Computes the Intersection over Union (IoU) with another box.
    double intersectionOverUnion(const BoundingBox& other) const noexcept;

    /// Clamps coordinates and dimensions so the box fits within [0, imgWidth) x [0, imgHeight).
    void clampToImage(int imgWidth, int imgHeight) noexcept;
};

/**
 * @brief Draws a visible rectangular bounding box directly onto an Image.
 *
 * Supports both 1-channel (grayscale) and 3/4-channel (color) images with
 * safe clipping at image boundaries.
 *
 * @param image The Image to draw onto (modified in-place).
 * @param box The bounding box to render.
 * @param r Red intensity (0-255).
 * @param g Green intensity (0-255).
 * @param b Blue intensity (0-255).
 * @param thickness Line thickness in pixels (default: 2).
 */
void drawBoundingBox(Image& image, const BoundingBox& box,
                     uint8_t r = 0, uint8_t g = 255, uint8_t b = 0, int thickness = 2);

/**
 * @brief Draws multiple bounding boxes onto a copy of the given image.
 *
 * If the input image is 1-channel grayscale, it is promoted to a 3-channel RGB image
 * so the bounding boxes are rendered in bright color.
 *
 * @param image Source image.
 * @param boxes List of bounding boxes to draw.
 * @param r Red component of box color.
 * @param g Green component of box color.
 * @param b Blue component of box color.
 * @param thickness Line thickness in pixels.
 * @return An annotated copy of the image.
 */
Image drawBoundingBoxes(const Image& image, const std::vector<BoundingBox>& boxes,
                        uint8_t r = 0, uint8_t g = 255, uint8_t b = 0, int thickness = 2);

/**
 * @brief Draws a ROTATED rectangle (a tilted face) onto an Image in place.
 *
 * The rectangle is centred at (cx, cy), has size (w x h) in its own frame and is rotated by
 * `degrees` with the same convention as fer::RotationFrame / DetectionResult::rollDegrees.
 * Each edge is drawn by stepping along it one pixel at a time and stamping a
 * thickness x thickness square.
 */
void drawRotatedRect(Image& image, double cx, double cy, double w, double h, double degrees,
                     uint8_t r = 0, uint8_t g = 255, uint8_t b = 0, int thickness = 2);

} // namespace fer
