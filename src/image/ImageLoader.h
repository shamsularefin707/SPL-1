#pragma once

#include "Image.h"
#include <string>

namespace fer {

// Uncompressed 8-, 24- and 32-bit BMP only.
class ImageLoader {
public:
    static Image loadBMP(const std::string& filepath);

    static void saveBMP(const std::string& filepath, const Image& image);

    static bool isBMP(const std::string& filepath);
};

} // namespace fer
