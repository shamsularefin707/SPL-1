#pragma once

#include "image/Image.h"
#include "FaceTemplate.h"
#include "BoundingBox.h"
#include <vector>
#include <cstdint>

namespace fer {

struct IntegralImage {
    int width{0};
    int height{0};
    int stride{0};
    std::vector<uint64_t> sum;
    std::vector<uint64_t> sqsum;

    IntegralImage() = default;
    explicit IntegralImage(const Image& img);

    bool isValid() const noexcept { return width > 0 && height > 0 && !sum.empty(); }

    uint64_t getRectSum(int x1, int y1, int x2, int y2) const noexcept;

    uint64_t getRectSqSum(int x1, int y1, int x2, int y2) const noexcept;

    double getRectMean(int x1, int y1, int x2, int y2) const noexcept;

    double getRectVariance(int x1, int y1, int x2, int y2) const noexcept;
};

class Similarity {
public:
    static double computeZNCC(const Image& a, const Image& b);

    static double computeMirrorSymmetry(const Image& gray, const BoundingBox& box);

    static double computeZNCCFast(const Image& image, int windowX, int windowY,
                                  const FaceTemplate& tmpl) noexcept;

    // Score in [0.0, 1.0] (Sinha relational constraints).
    static double computeFacialStructureScore(const Image& image,
                                              int windowX, int windowY,
                                              int windowW, int windowH,
                                              const IntegralImage* ii = nullptr) noexcept;

    static double computeFaceSimilarity(const Image& image,
                                        int windowX, int windowY,
                                        const FaceTemplate& tmpl,
                                        const IntegralImage* ii = nullptr,
                                        double znccWeight = 0.55,
                                        double structWeight = 0.45) noexcept;
};

} // namespace fer
