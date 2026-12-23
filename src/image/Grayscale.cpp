#include "Grayscale.h"

namespace fer {

Image toGrayscale(const Image& input) {
    if (!input.isValid()) {
        throw std::invalid_argument("toGrayscale: Input image is empty or invalid.");
    }

    int width = input.width();
    int height = input.height();
    int channels = input.channels();

    if (channels == 1) {
        return input;
    }

    Image grayImage(width, height, 1);

    if (channels == 3 || channels == 4) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                uint32_t r = input.getPixelFast(x, y, 0);
                uint32_t g = input.getPixelFast(x, y, 1);
                uint32_t b = input.getPixelFast(x, y, 2);

                uint8_t gray = static_cast<uint8_t>((r + g + b) / 3);

                grayImage.setPixelFast(x, y, 0, gray);
            }
        }
    } else {
        throw std::invalid_argument("toGrayscale: Unsupported number of channels (" +
                                     std::to_string(channels) + "). Expected 1, 3, or 4.");
    }

    return grayImage;
}

} // namespace fer
