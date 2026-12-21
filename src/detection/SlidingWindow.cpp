#include "SlidingWindow.h"
#include "Similarity.h"
#include <algorithm>

namespace fer {

std::vector<BoundingBox> SlidingWindow::scan(const Image& image,
                                             const FaceTemplate& tmpl,
                                             int strideX,
                                             int strideY,
                                             double threshold,
                                             const IntegralImage* ii,
                                             double znccWeight,
                                             double structWeight) {
    std::vector<BoundingBox> candidates;
    if (!image.isValid() || !tmpl.isValid()) {
        return candidates;
    }

    int imgW = image.width();
    int imgH = image.height();
    int winW = tmpl.width();
    int winH = tmpl.height();

    strideX = std::max(1, strideX);
    strideY = std::max(1, strideY);

    if (imgW < winW || imgH < winH) {
        return candidates;
    }

    int maxX = imgW - winW;
    int maxY = imgH - winH;
    int effStrideX = (imgW < 160) ? std::max(1, std::min(strideX, 2)) : strideX;
    int effStrideY = (imgH < 160) ? std::max(1, std::min(strideY, 2)) : strideY;

    for (int y = 0; y <= maxY; y += (y + effStrideY <= maxY ? effStrideY : (maxY - y > 0 ? maxY - y : 1))) {
        for (int x = 0; x <= maxX; x += (x + effStrideX <= maxX ? effStrideX : (maxX - x > 0 ? maxX - x : 1))) {
            double score = Similarity::computeFaceSimilarity(image, x, y, tmpl, ii, znccWeight, structWeight);
            if (score >= threshold) {
                candidates.emplace_back(x, y, winW, winH, score);
            }
        }
    }

    return candidates;
}

std::vector<BoundingBox> SlidingWindow::scanMultiTemplate(const Image& image,
                                                          const std::vector<FaceTemplate>& templates,
                                                          int strideX,
                                                          int strideY,
                                                          double threshold,
                                                          const IntegralImage* ii,
                                                          double znccWeight,
                                                          double structWeight,
                                                          size_t numPrimaryTemplates,
                                                          double secondaryGate) {
    std::vector<BoundingBox> candidates;
    if (!image.isValid() || templates.empty()) {
        return candidates;
    }

    int imgW = image.width();
    int imgH = image.height();
    int winW = templates[0].width();
    int winH = templates[0].height();

    strideX = std::max(1, strideX);
    strideY = std::max(1, strideY);

    if (imgW < winW || imgH < winH) {
        return candidates;
    }

    int maxX = imgW - winW;
    int maxY = imgH - winH;
    // Adaptive scale-aware stride: use finer stride on downscaled levels where 1 px corresponds to large original step
    int effStrideX = (imgW < 160) ? std::max(1, std::min(strideX, 2)) : strideX;
    int effStrideY = (imgH < 160) ? std::max(1, std::min(strideY, 2)) : strideY;
    const size_t nPrimary = (numPrimaryTemplates == 0 || numPrimaryTemplates > templates.size())
                                ? templates.size()
                                : numPrimaryTemplates;

    for (int y = 0; y <= maxY; y += (y + effStrideY <= maxY ? effStrideY : (maxY - y > 0 ? maxY - y : 1))) {
        for (int x = 0; x <= maxX; x += (x + effStrideX <= maxX ? effStrideX : (maxX - x > 0 ? maxX - x : 1))) {
            double bestScore = 0.0;
            for (size_t t = 0; t < nPrimary; ++t) {
                double score = Similarity::computeFaceSimilarity(image, x, y, templates[t], ii, znccWeight, structWeight);
                if (score > bestScore) {
                    bestScore = score;
                }
            }
            if (nPrimary < templates.size() && bestScore >= secondaryGate) {
                for (size_t t = nPrimary; t < templates.size(); ++t) {
                    double score = Similarity::computeFaceSimilarity(image, x, y, templates[t], ii, znccWeight, structWeight);
                    if (score > bestScore) {
                        bestScore = score;
                    }
                }
            }

            if (bestScore >= threshold) {
                candidates.emplace_back(x, y, winW, winH, bestScore);
            }
        }
    }

    return candidates;
}

} // namespace fer

