#pragma once

#include "Image.h"

namespace fer {

enum class InterpolationMethod {
    BILINEAR,
    NEAREST_NEIGHBOR
};

Image resize(const Image& input, int newWidth, int newHeight,
             InterpolationMethod method = InterpolationMethod::BILINEAR);

} // namespace fer
