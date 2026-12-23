#include "FaceTemplate.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace fer {

FaceTemplate::FaceTemplate(int width, int height,
                           const std::vector<double>& values,
                           const std::vector<double>& weights)
    : width_(width), height_(height), values_(values), weights_(weights) {
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("FaceTemplate: Dimensions must be positive.");
    }
    size_t expectedSize = static_cast<size_t>(width) * height;
    if (values_.size() != expectedSize) {
        throw std::invalid_argument("FaceTemplate: Values size mismatch.");
    }
    if (weights_.empty()) {
        weights_.assign(expectedSize, 1.0);
    } else if (weights_.size() != expectedSize) {
        throw std::invalid_argument("FaceTemplate: Weights size mismatch.");
    }

    precomputeStatistics();
}

void FaceTemplate::precomputeStatistics() {
    size_t n = values_.size();
    normalizedValues_.resize(n);

    weightSum_ = 0.0;
    double weightedSum = 0.0;

    for (size_t i = 0; i < n; ++i) {
        double w = weights_[i];
        weightSum_ += w;
        weightedSum += w * values_[i];
    }

    if (weightSum_ <= 0.0) {
        weightedMean_ = 0.0;
        weightedStdDev_ = 0.0;
        return;
    }

    weightedMean_ = weightedSum / weightSum_;

    double varianceSum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double diff = values_[i] - weightedMean_;
        varianceSum += weights_[i] * diff * diff;
    }

    weightedStdDev_ = std::sqrt(varianceSum);

    if (weightedStdDev_ > 1e-6) {
        for (size_t i = 0; i < n; ++i) {
            normalizedValues_[i] = (weights_[i] * (values_[i] - weightedMean_)) / weightedStdDev_;
        }
    } else {
        std::fill(normalizedValues_.begin(), normalizedValues_.end(), 0.0);
    }
}

FaceTemplate FaceTemplate::createCanonical(int width, int height) {
    std::vector<double> vals(width * height);
    std::vector<double> weights(width * height);

    for (int y = 0; y < height; ++y) {
        double ny = static_cast<double>(y + 0.5) / height;
        for (int x = 0; x < width; ++x) {
            double nx = static_cast<double>(x + 0.5) / width;

            double val = 140.0;

            // Forehead
            double dfh_x = (nx - 0.50) / 0.25;
            double dfh_y = (ny - 0.18) / 0.08;
            val += 25.0 * std::exp(-0.5 * (dfh_x * dfh_x + dfh_y * dfh_y));

            // Eyebrows
            double dleb_x = (nx - 0.31) / 0.12;
            double dleb_y = (ny - 0.30) / 0.04;
            val -= 30.0 * std::exp(-0.5 * (dleb_x * dleb_x + dleb_y * dleb_y));

            double dreb_x = (nx - 0.69) / 0.12;
            double dreb_y = (ny - 0.30) / 0.04;
            val -= 30.0 * std::exp(-0.5 * (dreb_x * dreb_x + dreb_y * dreb_y));

            // Eye sockets
            double dle_x = (nx - 0.31) / 0.09;
            double dle_y = (ny - 0.40) / 0.06;
            val -= 55.0 * std::exp(-0.5 * (dle_x * dle_x + dle_y * dle_y));

            double dre_x = (nx - 0.69) / 0.09;
            double dre_y = (ny - 0.40) / 0.06;
            val -= 55.0 * std::exp(-0.5 * (dre_x * dre_x + dre_y * dre_y));

            // Nose bridge
            double dn_x = (nx - 0.50) / 0.06;
            double dn_y = (ny - 0.46) / 0.12;
            val += 35.0 * std::exp(-0.5 * (dn_x * dn_x + dn_y * dn_y));

            // Cheeks
            double dlc_x = (nx - 0.24) / 0.10;
            double dlc_y = (ny - 0.54) / 0.08;
            val += 22.0 * std::exp(-0.5 * (dlc_x * dlc_x + dlc_y * dlc_y));

            double drc_x = (nx - 0.76) / 0.10;
            double drc_y = (ny - 0.54) / 0.08;
            val += 22.0 * std::exp(-0.5 * (drc_x * drc_x + drc_y * drc_y));

            // Mouth slit
            double dm_x = (nx - 0.50) / 0.16;
            double dm_y = (ny - 0.73) / 0.05;
            val -= 45.0 * std::exp(-0.5 * (dm_x * dm_x + dm_y * dm_y));

            // Chin
            double dc_x = (nx - 0.50) / 0.14;
            double dc_y = (ny - 0.88) / 0.06;
            val += 25.0 * std::exp(-0.5 * (dc_x * dc_x + dc_y * dc_y));

            // Weight mask: fades outside the face oval
            double dx = (nx - 0.5) / 0.40;
            double dy = (ny - 0.52) / 0.46;
            double r2 = dx * dx + dy * dy;
            double w = 1.0;
            if (r2 > 1.0) {
                w = 0.05;
            } else if (r2 > 0.6) {
                w = 1.0 - 0.95 * ((r2 - 0.6) / 0.4);
            }

            // T-zone extra weight
            if (ny >= 0.26 && ny <= 0.82 && nx >= 0.20 && nx <= 0.80) {
                w *= 1.4;
            }

            vals[y * width + x] = std::clamp(val, 0.0, 255.0);
            weights[y * width + x] = w;
        }
    }

    return FaceTemplate(width, height, vals, weights);
}

FaceTemplate FaceTemplate::createLeftLit(int width, int height) {
    std::vector<double> vals(width * height);
    std::vector<double> weights(width * height);

    for (int y = 0; y < height; ++y) {
        double ny = static_cast<double>(y + 0.5) / height;
        for (int x = 0; x < width; ++x) {
            double nx = static_cast<double>(x + 0.5) / width;

            double val = 140.0 + (0.5 - nx) * 32.0;

            // Forehead
            double dfh_x = (nx - 0.45) / 0.25;
            double dfh_y = (ny - 0.18) / 0.08;
            val += 25.0 * std::exp(-0.5 * (dfh_x * dfh_x + dfh_y * dfh_y));

            // Eyebrows
            double dleb_x = (nx - 0.31) / 0.12;
            double dleb_y = (ny - 0.30) / 0.04;
            val -= 28.0 * std::exp(-0.5 * (dleb_x * dleb_x + dleb_y * dleb_y));

            double dreb_x = (nx - 0.69) / 0.12;
            double dreb_y = (ny - 0.30) / 0.04;
            val -= 24.0 * std::exp(-0.5 * (dreb_x * dreb_x + dreb_y * dreb_y));

            // Eye sockets
            double dle_x = (nx - 0.31) / 0.09;
            double dle_y = (ny - 0.40) / 0.06;
            val -= 48.0 * std::exp(-0.5 * (dle_x * dle_x + dle_y * dle_y));

            double dre_x = (nx - 0.69) / 0.09;
            double dre_y = (ny - 0.40) / 0.06;
            val -= 42.0 * std::exp(-0.5 * (dre_x * dre_x + dre_y * dre_y));

            // Nose bridge
            double dn_x = (nx - 0.48) / 0.06;
            double dn_y = (ny - 0.46) / 0.12;
            val += 32.0 * std::exp(-0.5 * (dn_x * dn_x + dn_y * dn_y));

            // Cheeks
            double dlc_x = (nx - 0.24) / 0.10;
            double dlc_y = (ny - 0.54) / 0.08;
            val += 28.0 * std::exp(-0.5 * (dlc_x * dlc_x + dlc_y * dlc_y));

            double drc_x = (nx - 0.76) / 0.10;
            double drc_y = (ny - 0.54) / 0.08;
            val += 12.0 * std::exp(-0.5 * (drc_x * drc_x + drc_y * drc_y));

            // Mouth slit
            double dm_x = (nx - 0.50) / 0.16;
            double dm_y = (ny - 0.73) / 0.05;
            val -= 40.0 * std::exp(-0.5 * (dm_x * dm_x + dm_y * dm_y));

            // Chin
            double dc_x = (nx - 0.48) / 0.14;
            double dc_y = (ny - 0.88) / 0.06;
            val += 22.0 * std::exp(-0.5 * (dc_x * dc_x + dc_y * dc_y));

            double dx = (nx - 0.5) / 0.40;
            double dy = (ny - 0.52) / 0.46;
            double r2 = dx * dx + dy * dy;
            double w = 1.0;
            if (r2 > 1.0) {
                w = 0.05;
            } else if (r2 > 0.6) {
                w = 1.0 - 0.95 * ((r2 - 0.6) / 0.4);
            }
            if (ny >= 0.26 && ny <= 0.82 && nx >= 0.20 && nx <= 0.80) {
                w *= 1.3;
            }

            vals[y * width + x] = std::clamp(val, 0.0, 255.0);
            weights[y * width + x] = w;
        }
    }
    return FaceTemplate(width, height, vals, weights);
}

FaceTemplate FaceTemplate::createRightLit(int width, int height) {
    std::vector<double> vals(width * height);
    std::vector<double> weights(width * height);

    for (int y = 0; y < height; ++y) {
        double ny = static_cast<double>(y + 0.5) / height;
        for (int x = 0; x < width; ++x) {
            double nx = static_cast<double>(x + 0.5) / width;

            double val = 140.0 + (nx - 0.5) * 32.0;

            // Forehead
            double dfh_x = (nx - 0.55) / 0.25;
            double dfh_y = (ny - 0.18) / 0.08;
            val += 25.0 * std::exp(-0.5 * (dfh_x * dfh_x + dfh_y * dfh_y));

            // Eyebrows
            double dleb_x = (nx - 0.31) / 0.12;
            double dleb_y = (ny - 0.30) / 0.04;
            val -= 24.0 * std::exp(-0.5 * (dleb_x * dleb_x + dleb_y * dleb_y));

            double dreb_x = (nx - 0.69) / 0.12;
            double dreb_y = (ny - 0.30) / 0.04;
            val -= 28.0 * std::exp(-0.5 * (dreb_x * dreb_x + dreb_y * dreb_y));

            // Eye sockets
            double dle_x = (nx - 0.31) / 0.09;
            double dle_y = (ny - 0.40) / 0.06;
            val -= 42.0 * std::exp(-0.5 * (dle_x * dle_x + dle_y * dle_y));

            double dre_x = (nx - 0.69) / 0.09;
            double dre_y = (ny - 0.40) / 0.06;
            val -= 48.0 * std::exp(-0.5 * (dre_x * dre_x + dre_y * dre_y));

            // Nose bridge
            double dn_x = (nx - 0.52) / 0.06;
            double dn_y = (ny - 0.46) / 0.12;
            val += 32.0 * std::exp(-0.5 * (dn_x * dn_x + dn_y * dn_y));

            // Cheeks
            double dlc_x = (nx - 0.24) / 0.10;
            double dlc_y = (ny - 0.54) / 0.08;
            val += 12.0 * std::exp(-0.5 * (dlc_x * dlc_x + dlc_y * dlc_y));

            double drc_x = (nx - 0.76) / 0.10;
            double drc_y = (ny - 0.54) / 0.08;
            val += 28.0 * std::exp(-0.5 * (drc_x * drc_x + drc_y * drc_y));

            // Mouth slit
            double dm_x = (nx - 0.50) / 0.16;
            double dm_y = (ny - 0.73) / 0.05;
            val -= 40.0 * std::exp(-0.5 * (dm_x * dm_x + dm_y * dm_y));

            // Chin
            double dc_x = (nx - 0.52) / 0.14;
            double dc_y = (ny - 0.88) / 0.06;
            val += 22.0 * std::exp(-0.5 * (dc_x * dc_x + dc_y * dc_y));

            double dx = (nx - 0.5) / 0.40;
            double dy = (ny - 0.52) / 0.46;
            double r2 = dx * dx + dy * dy;
            double w = 1.0;
            if (r2 > 1.0) {
                w = 0.05;
            } else if (r2 > 0.6) {
                w = 1.0 - 0.95 * ((r2 - 0.6) / 0.4);
            }
            if (ny >= 0.26 && ny <= 0.82 && nx >= 0.20 && nx <= 0.80) {
                w *= 1.3;
            }

            vals[y * width + x] = std::clamp(val, 0.0, 255.0);
            weights[y * width + x] = w;
        }
    }
    return FaceTemplate(width, height, vals, weights);
}

FaceTemplate FaceTemplate::createSoftContour(int width, int height) {
    std::vector<double> vals(width * height);
    std::vector<double> weights(width * height);

    for (int y = 0; y < height; ++y) {
        double ny = static_cast<double>(y + 0.5) / height;
        for (int x = 0; x < width; ++x) {
            double nx = static_cast<double>(x + 0.5) / width;

            double val = 135.0;

            // Forehead
            double dfh_y = (ny - 0.20) / 0.12;
            val += 20.0 * std::exp(-0.5 * (dfh_y * dfh_y));

            // Eye region
            double de_y = (ny - 0.38) / 0.08;
            double de_x1 = (nx - 0.32) / 0.12;
            double de_x2 = (nx - 0.68) / 0.12;
            val -= 35.0 * std::exp(-0.5 * (de_x1 * de_x1 + de_y * de_y));
            val -= 35.0 * std::exp(-0.5 * (de_x2 * de_x2 + de_y * de_y));

            // Nose
            double dn_x = (nx - 0.50) / 0.10;
            double dn_y = (ny - 0.50) / 0.15;
            val += 25.0 * std::exp(-0.5 * (dn_x * dn_x + dn_y * dn_y));

            // Cheeks
            double dc_y = (ny - 0.56) / 0.12;
            double dc_x1 = (nx - 0.25) / 0.14;
            double dc_x2 = (nx - 0.75) / 0.14;
            val += 20.0 * std::exp(-0.5 * (dc_x1 * dc_x1 + dc_y * dc_y));
            val += 20.0 * std::exp(-0.5 * (dc_x2 * dc_x2 + dc_y * dc_y));

            // Mouth
            double dm_x = (nx - 0.50) / 0.20;
            double dm_y = (ny - 0.74) / 0.08;
            val -= 30.0 * std::exp(-0.5 * (dm_x * dm_x + dm_y * dm_y));

            // Chin
            double dch_x = (nx - 0.50) / 0.18;
            double dch_y = (ny - 0.88) / 0.08;
            val += 18.0 * std::exp(-0.5 * (dch_x * dch_x + dch_y * dch_y));

            double dx = (nx - 0.5) / 0.42;
            double dy = (ny - 0.52) / 0.46;
            double r2 = dx * dx + dy * dy;
            double w = 1.0;
            if (r2 > 1.0) {
                w = 0.05;
            } else if (r2 > 0.5) {
                w = 1.0 - 0.95 * ((r2 - 0.5) / 0.5);
            }

            vals[y * width + x] = std::clamp(val, 0.0, 255.0);
            weights[y * width + x] = w;
        }
    }
    return FaceTemplate(width, height, vals, weights);
}

FaceTemplate FaceTemplate::createHighContrast(int width, int height) {
    FaceTemplate tmpl = createCanonical(width, height);
    double mean = tmpl.weightedMean();
    for (double& v : tmpl.values_) {
        v = std::clamp(mean + (v - mean) * 1.35, 0.0, 255.0);
    }
    tmpl.precomputeStatistics();
    return tmpl;
}

FaceTemplate FaceTemplate::fromImage(const Image& img) {
    if (!img.isValid()) {
        throw std::invalid_argument("FaceTemplate: Invalid image.");
    }
    int w = img.width();
    int h = img.height();
    std::vector<double> vals(w * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            vals[y * w + x] = img.getPixelFast(x, y, 0);
        }
    }
    return FaceTemplate(w, h, vals);
}

FaceTemplate FaceTemplate::rotated(const FaceTemplate& src, double degrees) {
    if (!src.isValid()) {
        throw std::invalid_argument("FaceTemplate::rotated: source template is invalid.");
    }
    const int w = src.width();
    const int h = src.height();
    const double rad = degrees * 3.14159265358979323846 / 180.0;
    const double c = std::cos(rad);
    const double s = std::sin(rad);
    const double cx = 0.5 * (w - 1);
    const double cy = 0.5 * (h - 1);

    std::vector<double> vals(static_cast<size_t>(w) * h, 0.0);
    std::vector<double> wts(static_cast<size_t>(w) * h, 0.0);
    const auto& sv = src.values();
    const auto& sw = src.weights();

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            // Inverse rotation: where in the upright source does this output pixel come from?
            const double dx = x - cx;
            const double dy = y - cy;
            const double sx = cx + c * dx + s * dy;
            const double sy = cy - s * dx + c * dy;
            const size_t o = static_cast<size_t>(y) * w + x;
            if (sx < 0.0 || sy < 0.0 || sx > w - 1.0 || sy > h - 1.0) {
                continue; // outside the source window
            }
            const int x0 = static_cast<int>(std::floor(sx));
            const int y0 = static_cast<int>(std::floor(sy));
            const int x1 = std::min(x0 + 1, w - 1);
            const int y1 = std::min(y0 + 1, h - 1);
            const double fx = sx - x0;
            const double fy = sy - y0;
            auto bil = [&](const std::vector<double>& a) {
                return (1 - fx) * (1 - fy) * a[static_cast<size_t>(y0) * w + x0] +
                       fx * (1 - fy) * a[static_cast<size_t>(y0) * w + x1] +
                       (1 - fx) * fy * a[static_cast<size_t>(y1) * w + x0] +
                       fx * fy * a[static_cast<size_t>(y1) * w + x1];
            };
            vals[o] = bil(sv);
            wts[o] = bil(sw);
        }
    }
    return FaceTemplate(w, h, vals, wts);
}

std::vector<FaceTemplate> FaceTemplate::getDefaultTemplates(int width, int height) {
    return {
        createCanonical(width, height),
        createLeftLit(width, height),
        createRightLit(width, height)
    };
}

} // namespace fer
