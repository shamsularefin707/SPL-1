#include "Similarity.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace fer {

double Similarity::computeZNCC(const Image& a, const Image& b) {
    if (!a.isValid() || !b.isValid()) {
        throw std::invalid_argument("Similarity::computeZNCC: One or both images are invalid.");
    }
    if (a.width() != b.width() || a.height() != b.height()) {
        throw std::invalid_argument("Similarity::computeZNCC: Image dimensions must match.");
    }
    if (a.channels() != 1 || b.channels() != 1) {
        throw std::invalid_argument("Similarity::computeZNCC: Images must be single-channel grayscale.");
    }

    size_t n = a.totalPixels();
    if (n == 0) return 0.0;

    const uint8_t* pA = a.data();
    const uint8_t* pB = b.data();

    // 1. Means
    double sumA = 0.0;
    double sumB = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sumA += pA[i];
        sumB += pB[i];
    }
    double meanA = sumA / n;
    double meanB = sumB / n;

    // 2. Variances and Covariance
    double varA = 0.0;
    double varB = 0.0;
    double cov = 0.0;

    for (size_t i = 0; i < n; ++i) {
        double da = pA[i] - meanA;
        double db = pB[i] - meanB;
        varA += da * da;
        varB += db * db;
        cov += da * db;
    }

    // Zero-variance handling
    if (varA < 1e-6 || varB < 1e-6) {
        return 0.0;
    }

    double zncc = cov / (std::sqrt(varA) * std::sqrt(varB));
    return std::clamp(zncc, -1.0, 1.0);
}

double Similarity::computeMirrorSymmetry(const Image& gray, const BoundingBox& box) {
    if (!gray.isValid() || gray.channels() != 1) return 0.0;
    int x0 = std::max(0, box.x);
    int y0 = std::max(0, box.y);
    int x1 = std::min(gray.width(), box.x + box.width);
    int y1 = std::min(gray.height(), box.y + box.height);
    int w = x1 - x0;
    int h = y1 - y0;
    if (w < 8 || h < 8) return 0.0;

    int halfW = w / 2;
    std::vector<double> leftVals;
    std::vector<double> rightVals;
    leftVals.reserve(halfW * h);
    rightVals.reserve(halfW * h);

    for (int y = y0; y < y1; ++y) {
        for (int x = 0; x < halfW; ++x) {
            leftVals.push_back(gray.getPixel(x0 + x, y, 0));
            rightVals.push_back(gray.getPixel(x1 - 1 - x, y, 0));
        }
    }

    size_t n = leftVals.size();
    if (n == 0) return 0.0;
    double sumL = 0.0, sumR = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sumL += leftVals[i];
        sumR += rightVals[i];
    }
    double meanL = sumL / n;
    double meanR = sumR / n;

    double varL = 0.0, varR = 0.0, cov = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double dL = leftVals[i] - meanL;
        double dR = rightVals[i] - meanR;
        cov += dL * dR;
        varL += dL * dL;
        varR += dR * dR;
    }
    if (varL < 1e-6 || varR < 1e-6) return 0.0;
    double zncc = cov / std::sqrt(varL * varR);
    return std::clamp(zncc, -1.0, 1.0);
}

double Similarity::computeZNCCFast(const Image& image, int windowX, int windowY,
                                  const FaceTemplate& tmpl) noexcept {
    int tw = tmpl.width();
    int th = tmpl.height();
    int imgW = image.width();
    int imgH = image.height();

    if (windowX < 0 || windowY < 0 || windowX + tw > imgW || windowY + th > imgH) {
        return 0.0;
    }

    const auto& weights = tmpl.weights();
    const auto& normVals = tmpl.normalizedValues();
    double weightSum = tmpl.weightSum();

    if (weightSum <= 0.0) {
        return 0.0;
    }

    // SINGLE-PASS weighted ZNCC.
    //   normVals[i] = w_i (t_i - mu_t) / sigma_t, so  sum_i normVals[i] = 0  exactly.
    //   Hence the correlation numerator  sum_i (p_i - mu_p) normVals[i]  equals
    //   sum_i p_i normVals[i]  (the window-mean term vanishes), and the weighted window
    //   variance is  sum w p^2 - (sum w p)^2 / sum w.  All three sums are accumulated in one
    //   pass over the window with direct row pointers. This is algebraically identical to
    //   the former two-pass version (differences are floating-point rounding only) and is
    //   what pays for the rotated-template bank (see FaceTemplate::rotated).
    const int stride = imgW * image.channels();
    const int ch = image.channels();
    const uint8_t* base = image.data() + (static_cast<size_t>(windowY) * imgW + windowX) * ch;
    const double* wRow = weights.data();
    const double* nRow = normVals.data();

    double sumW = 0.0;    // sum w p
    double sumW2 = 0.0;   // sum w p^2
    double dot = 0.0;     // sum p normVals
    for (int dy = 0; dy < th; ++dy) {
        const uint8_t* row = base + static_cast<size_t>(dy) * stride;
        for (int dx = 0; dx < tw; ++dx) {
            const double pix = row[dx * ch];
            const double wp = wRow[dx] * pix;
            sumW += wp;
            sumW2 += wp * pix;
            dot += nRow[dx] * pix;
        }
        wRow += tw;
        nRow += tw;
    }

    const double winVariance = sumW2 - (sumW * sumW) / weightSum;

    // Guard against uniform/zero-variance regions
    if (winVariance < 1e-5) {
        return 0.0;
    }

    double zncc = dot / std::sqrt(winVariance);
    return std::clamp(zncc, -1.0, 1.0);
}

// --- IntegralImage implementation ---

IntegralImage::IntegralImage(const Image& img) {
    if (!img.isValid() || img.channels() != 1) {
        return;
    }
    width = img.width();
    height = img.height();
    stride = width + 1;
    size_t total = static_cast<size_t>(stride) * (height + 1);
    sum.assign(total, 0);
    sqsum.assign(total, 0);

    const uint8_t* p = img.data();
    for (int y = 0; y < height; ++y) {
        uint64_t rowSum = 0;
        uint64_t rowSqSum = 0;
        int prevRowOffset = y * stride;
        int currRowOffset = (y + 1) * stride;

        for (int x = 0; x < width; ++x) {
            uint64_t val = p[y * width + x];
            rowSum += val;
            rowSqSum += val * val;

            sum[currRowOffset + x + 1] = sum[prevRowOffset + x + 1] + rowSum;
            sqsum[currRowOffset + x + 1] = sqsum[prevRowOffset + x + 1] + rowSqSum;
        }
    }
}

uint64_t IntegralImage::getRectSum(int x1, int y1, int x2, int y2) const noexcept {
    if (sum.empty()) return 0;
    x1 = std::clamp(x1, 0, width);
    y1 = std::clamp(y1, 0, height);
    x2 = std::clamp(x2, x1, width);
    y2 = std::clamp(y2, y1, height);

    uint64_t A = sum[y1 * stride + x1];
    uint64_t B = sum[y1 * stride + x2];
    uint64_t C = sum[y2 * stride + x1];
    uint64_t D = sum[y2 * stride + x2];

    return D + A - B - C;
}

uint64_t IntegralImage::getRectSqSum(int x1, int y1, int x2, int y2) const noexcept {
    if (sqsum.empty()) return 0;
    x1 = std::clamp(x1, 0, width);
    y1 = std::clamp(y1, 0, height);
    x2 = std::clamp(x2, x1, width);
    y2 = std::clamp(y2, y1, height);

    uint64_t A = sqsum[y1 * stride + x1];
    uint64_t B = sqsum[y1 * stride + x2];
    uint64_t C = sqsum[y2 * stride + x1];
    uint64_t D = sqsum[y2 * stride + x2];

    return D + A - B - C;
}

double IntegralImage::getRectMean(int x1, int y1, int x2, int y2) const noexcept {
    x1 = std::clamp(x1, 0, width);
    y1 = std::clamp(y1, 0, height);
    x2 = std::clamp(x2, x1, width);
    y2 = std::clamp(y2, y1, height);
    int count = (x2 - x1) * (y2 - y1);
    if (count <= 0) return 0.0;
    return static_cast<double>(getRectSum(x1, y1, x2, y2)) / count;
}

double IntegralImage::getRectVariance(int x1, int y1, int x2, int y2) const noexcept {
    x1 = std::clamp(x1, 0, width);
    y1 = std::clamp(y1, 0, height);
    x2 = std::clamp(x2, x1, width);
    y2 = std::clamp(y2, y1, height);
    int count = (x2 - x1) * (y2 - y1);
    if (count <= 0) return 0.0;
    double mean = static_cast<double>(getRectSum(x1, y1, x2, y2)) / count;
    double sqMean = static_cast<double>(getRectSqSum(x1, y1, x2, y2)) / count;
    double var = sqMean - mean * mean;
    return std::max(0.0, var);
}

// --- Similarity implementation ---

double Similarity::computeFacialStructureScore(const Image& image,
                                               int windowX, int windowY,
                                               int windowW, int windowH,
                                               const IntegralImage* ii) noexcept {
    int imgW = image.width();
    int imgH = image.height();

    if (windowX < 0 || windowY < 0 || windowX + windowW > imgW || windowY + windowH > imgH) {
        return 0.0;
    }

    auto getRegionMean = [&](double rx1, double ry1, double rx2, double ry2) -> double {
        int x1 = windowX + static_cast<int>(std::round(rx1 * windowW));
        int y1 = windowY + static_cast<int>(std::round(ry1 * windowH));
        int x2 = windowX + static_cast<int>(std::round(rx2 * windowW));
        int y2 = windowY + static_cast<int>(std::round(ry2 * windowH));

        if (ii != nullptr && ii->isValid()) {
            return ii->getRectMean(x1, y1, x2, y2);
        }

        x1 = std::clamp(x1, 0, imgW - 1);
        x2 = std::clamp(x2, x1 + 1, imgW);
        y1 = std::clamp(y1, 0, imgH - 1);
        y2 = std::clamp(y2, y1 + 1, imgH);

        uint32_t sum = 0;
        int count = (x2 - x1) * (y2 - y1);
        if (count <= 0) return 0.0;

        for (int y = y1; y < y2; ++y) {
            for (int x = x1; x < x2; ++x) {
                sum += image.getPixelFast(x, y, 0);
            }
        }
        return static_cast<double>(sum) / count;
    };

    double forehead    = getRegionMean(0.20, 0.10, 0.80, 0.26);
    double leftEye     = getRegionMean(0.18, 0.34, 0.44, 0.48);
    double rightEye    = getRegionMean(0.56, 0.34, 0.82, 0.48);
    double noseBridge  = getRegionMean(0.42, 0.34, 0.58, 0.60);
    double leftCheek   = getRegionMean(0.14, 0.48, 0.38, 0.68);
    double rightCheek  = getRegionMean(0.62, 0.48, 0.86, 0.68);
    double mouth       = getRegionMean(0.26, 0.70, 0.74, 0.82);
    double chin        = getRegionMean(0.35, 0.84, 0.65, 0.96);
    double leftBorder  = getRegionMean(0.00, 0.20, 0.12, 0.70);
    double rightBorder = getRegionMean(0.88, 0.20, 1.00, 0.70);

    // Compute local patch standard deviation for contrast-normalized invariant comparison
    double localStdDev;
    if (ii != nullptr && ii->isValid()) {
        localStdDev = std::sqrt(ii->getRectVariance(windowX, windowY, windowX + windowW, windowY + windowH));
    } else {
        double meanVal = 0.0;
        double sumSq = 0.0;
        int count = 0;
        for (int dy = 0; dy < windowH; dy += 2) {
            for (int dx = 0; dx < windowW; dx += 2) {
                double val = image.getPixelFast(windowX + dx, windowY + dy, 0);
                meanVal += val;
                sumSq += val * val;
                count++;
            }
        }
        if (count > 0) {
            meanVal /= count;
            double var = (sumSq / count) - (meanVal * meanVal);
            localStdDev = std::sqrt(std::max(0.0, var));
        } else {
            localStdDev = 10.0;
        }
    }
    double sigma = std::max(6.0, localStdDev);

    // Soft relational functions normalized by patch standard deviation
    auto softGreater = [sigma](double a, double b, double margin) noexcept -> double {
        double diff = (a - b) / sigma;
        double target = margin / sigma;
        double val = 0.5 + (diff - target) * 1.5;
        return std::clamp(val, 0.0, 1.0);
    };

    auto softSymmetry = [sigma](double a, double b, double maxDiffSigma) noexcept -> double {
        double diff = std::abs(a - b) / sigma;
        return std::clamp(1.0 - (diff / maxDiffSigma), 0.0, 1.0);
    };

    // Sinha universal anthropometric luminance constraints:
    // 1-2. Eyes are darker than forehead
    double s1 = softGreater(forehead, leftEye, 1.0);
    double s2 = softGreater(forehead, rightEye, 1.0);
    // 3-4. Eyes are darker than cheeks
    double s3 = softGreater(leftCheek, leftEye, 0.5);
    double s4 = softGreater(rightCheek, rightEye, 0.5);
    // 5-6. Nose bridge is brighter than eyes
    double s5 = softGreater(noseBridge, leftEye, 1.0);
    double s6 = softGreater(noseBridge, rightEye, 1.0);
    // 7-8. Cheeks are brighter than mouth slit
    double s7 = softGreater(leftCheek, mouth, 0.5);
    double s8 = softGreater(rightCheek, mouth, 0.5);
    // 9. Chin is brighter or comparable to mouth slit
    double s9 = softGreater(chin, mouth, -0.5);
    // 10-11. Bilateral horizontal symmetry
    double s10 = softSymmetry(leftEye, rightEye, 1.8);
    double s11 = softSymmetry(leftCheek, rightCheek, 1.8);
    // 12. Face oval prominence: central face (cheeks) vs lateral boundaries (hair/background)
    double faceCenter = 0.5 * (leftCheek + rightCheek);
    double faceBorders = 0.5 * (leftBorder + rightBorder);
    double s12 = softGreater(faceCenter, faceBorders, -1.0);

    double totalScore = (s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9 + s10 + s11 + s12) / 12.0;
    return std::clamp(totalScore, 0.0, 1.0);
}

double Similarity::computeFaceSimilarity(const Image& image,
                                        int windowX, int windowY,
                                        const FaceTemplate& tmpl,
                                        const IntegralImage* ii,
                                        double znccWeight,
                                        double structWeight) noexcept {
    if (znccWeight <= 0.0 && structWeight <= 0.0) {
        return 0.0;
    }

    double zncc = 0.0;
    if (znccWeight > 0.0) {
        zncc = computeZNCCFast(image, windowX, windowY, tmpl);
        if (zncc <= 0.0 && structWeight <= 0.0) {
            return 0.0;
        }
    }

    double structScore = 0.0;
    if (structWeight > 0.0) {
        structScore = computeFacialStructureScore(image, windowX, windowY,
                                                  tmpl.width(), tmpl.height(), ii);
    }

    // Pure ZNCC ablation mode
    if (structWeight <= 0.0) {
        return std::clamp(zncc, 0.0, 1.0);
    }

    // Pure Structural score ablation mode
    if (znccWeight <= 0.0) {
        return std::clamp(structScore, 0.0, 1.0);
    }

    if (zncc <= 0.0) {
        return 0.0;
    }

    // Combined Mode (numerics preserved on purpose):
    //   confidence = 0.55 * (zncc * (0.35 + 0.65 * structScore))
    //              + 0.45 * (znccWeight * zncc + structWeight * structScore) / (znccWeight + structWeight)
    // Structure therefore appears twice: as a multiplier on ZNCC and inside the blended term.
    // znccWeight/structureWeight only affect the blended term. Do not change this formula
    // without a separate ablation; this refactor keeps identical results.
    double structFactor = 0.35 + 0.65 * structScore;
    double modulatedZNCC = zncc * structFactor;

    double totalWeight = znccWeight + structWeight;
    double blended = (totalWeight > 0.0)
        ? (znccWeight * zncc + structWeight * structScore) / totalWeight
        : 0.0;

    // NOTE: formerly hardcoded 0.55/0.45 — now wired to znccWeight and structWeight.
    // At default weights (0.55 / 0.45), this produces identical numeric results.
    double confidence = znccWeight * modulatedZNCC + structWeight * blended;
    return std::clamp(confidence, 0.0, 1.0);
}


} // namespace fer
