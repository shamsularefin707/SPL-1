#pragma once

#include "Image.h"

namespace fer {

// Gray = (R + G + B) / 3
Image toGrayscale(const Image& input);

} // namespace fer
