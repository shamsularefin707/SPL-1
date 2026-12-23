#pragma once

#include "Image.h"
#include <string>
#include <cstdint>

namespace fer {

// Supported: A-Z (lower case is drawn as upper case), 0-9, space and % . : - ( ) /
void drawText(Image& image, int x, int y, const std::string& text, int scale,
              uint8_t r, uint8_t g, uint8_t b,
              bool filled = false, uint8_t bgR = 0, uint8_t bgG = 0, uint8_t bgB = 0);

int textWidth(const std::string& text, int scale);

int textHeight(int scale);

} // namespace fer
