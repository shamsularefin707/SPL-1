#pragma once

#include "image/Image.h"
#include <vector>
#include <cstdint>
#include <cstddef>

namespace fer {

/**
 * @brief Represents a canonical 2D spatial intensity and structural template of human faces.
 *
 * Encapsulates an anthropometric facial luminance model with an elliptical spatial
 * apodization mask and precomputed normalized values for rapid ZNCC calculation.
 */
class FaceTemplate {
public:
    FaceTemplate() = default;

    /**
     * @brief Constructs a FaceTemplate from raw 2D pixel values and optional spatial weights.
     */
    FaceTemplate(int width, int height,
                 const std::vector<double>& values,
                 const std::vector<double>& weights = {});

    // --- Getters ---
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

    // --- Factory Methods ---

    /**
     * @brief Creates the canonical anthropometric face template under ambient frontal lighting.
     */
    static FaceTemplate createCanonical(int width = 32, int height = 32);

    /**
     * @brief Creates an anthropometric template with higher edge contrast for varied lighting.
     */
    static FaceTemplate createHighContrast(int width = 32, int height = 32);

    /**
     * @brief Creates a face template modeling lateral left illumination (left cheek/eye brighter).
     */
    static FaceTemplate createLeftLit(int width = 32, int height = 32);

    /**
     * @brief Creates a face template modeling lateral right illumination (right cheek/eye brighter).
     */
    static FaceTemplate createRightLit(int width = 32, int height = 32);

    /**
     * @brief Creates a smooth low-frequency template capturing the facial oval and T-zone.
     */
    static FaceTemplate createSoftContour(int width = 32, int height = 32);

    /**
     * @brief Creates a template from a 1-channel grayscale image.
     */
    static FaceTemplate fromImage(const Image& img);

    /**
     * @brief Returns a default collection of complementary face templates.
     */
    static std::vector<FaceTemplate> getDefaultTemplates(int width = 32, int height = 32);

    /**
     * @brief Returns a copy of @p src rotated in-plane by @p degrees about the window centre
     *        (positive = counter-clockwise in image coordinates, i.e. a head rolled towards
     *        its left shoulder as seen by the viewer).
     *
     * WHY: all hand-made templates are upright, so a face with even ~10 degrees of head roll
     * scores lower than textured background (see docs/FACE_DETECTION.md, "false-positive
     * analysis"). Scanning with a small bank of rotated copies gives the first stage
     * roll tolerance without rotating the image itself.
     *
     * HOW: inverse mapping with bilinear interpolation of both the intensity values and the
     * weight mask. Samples that fall outside the source window get weight 0, so they do not
     * take part in the ZNCC; the mask is renormalised by precomputeStatistics().
     * Complexity O(width * height).
     */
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
