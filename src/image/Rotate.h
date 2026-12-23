#pragma once

#include "Image.h"

namespace fer {

// Image coordinates have y pointing down. R(theta) = [[c, -s], [s, c]]
struct RotationFrame {
    double degrees{0.0};
    double cosT{1.0};
    double sinT{0.0};
    double srcCx{0.0}, srcCy{0.0};
    double dstCx{0.0}, dstCy{0.0};
    int dstWidth{0}, dstHeight{0};

    static RotationFrame make(int srcW, int srcH, double degrees);

    void toSource(double xr, double yr, double& xs, double& ys) const noexcept {
        const double dx = xr - dstCx, dy = yr - dstCy;
        xs = srcCx + cosT * dx - sinT * dy;
        ys = srcCy + sinT * dx + cosT * dy;
    }

    void toRotated(double xs, double ys, double& xr, double& yr) const noexcept {
        const double dx = xs - srcCx, dy = ys - srcCy;
        xr = dstCx + cosT * dx + sinT * dy;
        yr = dstCy - sinT * dx + cosT * dy;
    }
};

// validMask: 255 where the pixel came from the source, 0 in the empty corners.
Image rotateImage(const Image& src, const RotationFrame& frame, uint8_t fillValue = 0,
                  Image* validMask = nullptr);

// Samples an upright (outW x outH) patch from a rotated rectangle of the source.
Image sampleRotatedRect(const Image& src, double cx, double cy, double rectW, double rectH,
                        double degrees, int outW, int outH);

} // namespace fer
