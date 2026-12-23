#pragma once

#include "image/Image.h"
#include <vector>
#include <cstdint>
#include <cstddef>

namespace fer {

class FaceTemplate {
public:
    FaceTemplate() = default;

    FaceTemplate(int width, int height,
                 const std::vector<double>& values,
                 const std::vector<double>& weights = {});

    int width() const noexcept { return width_; }
    int height() const noexcept { return height_; }
    size_t size() const noexcept { return static_cast<size_t>(width_) * height_; }

    const std::vector<double>& values() const noexcept { return values_; }
    const std::vector<double>& weights() const noexcept { return weights_; }
    const std::vector<double>& normalizedValues() const noexcept { return normalizedValues_; }

    double weightedMean() const noexcept { return weightedMean_; }
    double weightedStdDev() const noexcept { return weightedStdDev_; }
    double weightSum() const noexcept { return weightSum_; }

    bool isValid() const noexcept { return width_ > 0 && height_ > 0 && !values_.empty(); }

    static FaceTemplate createCanonical(int width = 32, int height = 32);

    static FaceTemplate createHighContrast(int width = 32, int height = 32);

    static FaceTemplate createLeftLit(int width = 32, int height = 32);

    static FaceTemplate createRightLit(int width = 32, int height = 32);

    static FaceTemplate createSoftContour(int width = 32, int height = 32);

    static FaceTemplate fromImage(const Image& img);

    static std::vector<FaceTemplate> getDefaultTemplates(int width = 32, int height = 32);

    // Positive degrees = counter-clockwise in image coordinates.
    static FaceTemplate rotated(const FaceTemplate& src, double degrees);

private:
    int width_{0};
    int height_{0};
    std::vector<double> values_;
    std::vector<double> weights_;
    std::vector<double> normalizedValues_;

    double weightedMean_{0.0};
    double weightedStdDev_{0.0};
    double weightSum_{0.0};

    void precomputeStatistics();
};

} // namespace fer
