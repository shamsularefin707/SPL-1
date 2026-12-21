#include "FaceVerifier.h"
#include "FaceTemplate.h"
#include "ImagePyramid.h"
#include "Similarity.h"
#include "SlidingWindow.h"
#include "image/Grayscale.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace fer {

// ============================ EigenspaceMixture ============================

namespace {
constexpr char kMixMagic[8] = {'F', 'E', 'R', 'N', 'F', 'M', '0', '1'};

double squaredDistance(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        s += d * d;
    }
    return s;
}
} // namespace

EigenspaceMixture EigenspaceMixture::train(const std::vector<std::vector<double>>& vectors, int patchSize,
                                           int numClusters, int componentsPerCluster, int kMeansIterations) {
    const size_t D = static_cast<size_t>(patchSize) * patchSize;
    if (vectors.size() <= D || numClusters < 1) {
        throw std::invalid_argument("EigenspaceMixture::train: need more vectors than dimensions.");
    }
    const size_t M = vectors.size();

    // 1. Deterministic farthest-point initialisation (every 7th vector is a candidate, to keep
    //    it cheap): start at vector 0, then repeatedly add the candidate farthest from all
    //    centres chosen so far. Spreads the initial centres over the different textures.
    std::vector<std::vector<double>> centres{vectors[0]};
    while (static_cast<int>(centres.size()) < numClusters) {
        double best = -1.0;
        size_t bestIdx = 0;
        for (size_t i = 0; i < M; i += 7) {
            double nearest = std::numeric_limits<double>::max();
            for (const auto& c : centres) nearest = std::min(nearest, squaredDistance(vectors[i], c));
            if (nearest > best) {
                best = nearest;
                bestIdx = i;
            }
        }
        centres.push_back(vectors[bestIdx]);
    }

    // 2. Lloyd iterations: assign to nearest centre, move centre to the mean of its members.
    std::vector<int> assign(M, 0);
    for (int it = 0; it < kMeansIterations; ++it) {
        for (size_t i = 0; i < M; ++i) {
            double best = std::numeric_limits<double>::max();
            for (int c = 0; c < numClusters; ++c) {
                const double d = squaredDistance(vectors[i], centres[c]);
                if (d < best) {
                    best = d;
                    assign[i] = c;
                }
            }
        }
        for (int c = 0; c < numClusters; ++c) {
            std::vector<double> mean(D, 0.0);
            size_t n = 0;
            for (size_t i = 0; i < M; ++i) {
                if (assign[i] != c) continue;
                for (size_t k = 0; k < D; ++k) mean[k] += vectors[i][k];
                ++n;
            }
            if (n > 0) {
                for (double& v : mean) v /= static_cast<double>(n);
                centres[c] = std::move(mean);
            }
        }
    }

    // 3. One PCA model per (large enough) cluster.
    EigenspaceMixture mix;
    size_t used = 0;
    std::vector<size_t> counts;
    for (int c = 0; c < numClusters; ++c) {
        std::vector<std::vector<double>> members;
        for (size_t i = 0; i < M; ++i) {
            if (assign[i] == c) members.push_back(vectors[i]);
        }
        if (members.size() <= D + 10) continue; // too few samples for a D-dimensional covariance
        mix.components_.push_back(FaceSpaceModel::trainFromVectors(members, patchSize, componentsPerCluster));
        counts.push_back(members.size());
        used += members.size();
    }
    if (mix.components_.empty()) {
        throw std::runtime_error("EigenspaceMixture::train: every cluster was too small.");
    }
    for (size_t n : counts) mix.weights_.push_back(static_cast<double>(n) / static_cast<double>(used));
    return mix;
}

double EigenspaceMixture::negLogLikelihood(const std::vector<double>& x) const {
    if (!isValid()) {
        throw std::logic_error("EigenspaceMixture::negLogLikelihood: model not trained/loaded.");
    }
    const double D = static_cast<double>(x.size());
    // log p(x) = log sum_c pi_c p_c(x), with log p_c(x) = -D/2 * n_c(x). Log-sum-exp for stability.
    std::vector<double> t(components_.size());
    double m = -std::numeric_limits<double>::max();
    for (size_t c = 0; c < components_.size(); ++c) {
        t[c] = std::log(weights_[c]) - 0.5 * D * components_[c].negLogLikelihood(x);
        m = std::max(m, t[c]);
    }
    double s = 0.0;
    for (double v : t) s += std::exp(v - m);
    return -2.0 * (m + std::log(s)) / D;
}

void EigenspaceMixture::save(const std::string& path) const {
    if (!isValid()) {
        throw std::logic_error("EigenspaceMixture::save: model is not valid.");
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("EigenspaceMixture::save: cannot open " + path);
    }
    out.write(kMixMagic, sizeof(kMixMagic));
    const int32_t C = static_cast<int32_t>(components_.size());
    out.write(reinterpret_cast<const char*>(&C), sizeof(C));
    for (size_t c = 0; c < components_.size(); ++c) {
        out.write(reinterpret_cast<const char*>(&weights_[c]), sizeof(double));
        components_[c].write(out);
    }
    if (!out) {
        throw std::runtime_error("EigenspaceMixture::save: write failed for " + path);
    }
}

EigenspaceMixture EigenspaceMixture::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("EigenspaceMixture::load: cannot open " + path);
    }
    char magic[8];
    in.read(magic, sizeof(magic));
    if (!in || std::memcmp(magic, kMixMagic, sizeof(kMixMagic)) != 0) {
        throw std::runtime_error("EigenspaceMixture::load: bad magic header in " + path +
                                 " (retrain with: make face_space_model)");
    }
    int32_t C = 0;
    in.read(reinterpret_cast<char*>(&C), sizeof(C));
    if (!in || C < 1 || C > 1000) {
        throw std::runtime_error("EigenspaceMixture::load: corrupt header in " + path);
    }
    EigenspaceMixture mix;
    for (int32_t c = 0; c < C; ++c) {
        double w = 0.0;
        in.read(reinterpret_cast<char*>(&w), sizeof(w));
        if (!in || !(w > 0.0)) {
            throw std::runtime_error("EigenspaceMixture::load: bad weight in " + path);
        }
        mix.weights_.push_back(w);
        mix.components_.push_back(FaceSpaceModel::read(in, path));
        if (mix.components_.back().patchSize() != mix.components_.front().patchSize()) {
            throw std::runtime_error("EigenspaceMixture::load: inconsistent patch sizes in " + path);
        }
    }
    return mix;
}

// ================================ FaceVerifier ================================

FaceVerifier::FaceVerifier(FaceSpaceModel face, EigenspaceMixture nonFace)
    : face_(std::move(face)), nonFace_(std::move(nonFace)) {}

FaceVerifier FaceVerifier::load(const std::string& faceModelPath, const std::string& nonFaceModelPath) {
    FaceVerifier v(FaceSpaceModel::load(faceModelPath), EigenspaceMixture::load(nonFaceModelPath));
    if (!v.isValid()) {
        throw std::runtime_error("FaceVerifier::load: face and non-face models have different patch sizes.");
    }
    return v;
}

bool FaceVerifier::isValid() const noexcept {
    return face_.isValid() && nonFace_.isValid() && face_.patchSize() == nonFace_.patchSize();
}

double FaceVerifier::logLikelihoodRatio(const std::vector<double>& x) const {
    if (!isValid()) {
        throw std::logic_error("FaceVerifier::logLikelihoodRatio: models not loaded.");
    }
    // A face is (nearly) left-right symmetric, so a window and its mirror image are two views of
    // the same evidence. Averaging the two ratios halves the noise of a single measurement
    // (window-level AUC 0.914 -> 0.922 dev, 0.860 -> 0.878 stress).
    const int S = patchSize();
    std::vector<double> mirrored(x.size());
    for (int y = 0; y < S; ++y) {
        for (int c = 0; c < S; ++c) {
            mirrored[static_cast<size_t>(y) * S + c] = x[static_cast<size_t>(y) * S + (S - 1 - c)];
        }
    }
    const double direct = nonFace_.negLogLikelihood(x) - face_.negLogLikelihood(x);
    const double mirror = nonFace_.negLogLikelihood(mirrored) - face_.negLogLikelihood(mirrored);
    return 0.5 * (direct + mirror);
}

double FaceVerifier::logLikelihoodRatio(const Image& gray, int x, int y, int w, int h) const {
    return logLikelihoodRatio(FaceSpaceModel::vectorizeRegion(gray, x, y, w, h, patchSize()));
}

std::vector<std::vector<double>> FaceVerifier::nearMissFragments(const Image& faceGray, int patchSize) {
    if (!faceGray.isValid() || faceGray.channels() != 1) {
        throw std::invalid_argument("FaceVerifier::nearMissFragments: needs a 1-channel image.");
    }
    const int W = faceGray.width();
    const int H = faceGray.height();
    const int cw = static_cast<int>(std::lround(0.6 * W));
    const int ch = static_cast<int>(std::lround(0.6 * H));
    const int ox = W - cw;
    const int oy = H - ch;
    std::vector<std::vector<double>> out;
    out.reserve(6);
    out.push_back(FaceSpaceModel::vectorizeRegion(faceGray, 0, 0, W, ch, patchSize));   // top 60%
    out.push_back(FaceSpaceModel::vectorizeRegion(faceGray, 0, oy, W, ch, patchSize));  // bottom 60%
    out.push_back(FaceSpaceModel::vectorizeRegion(faceGray, 0, 0, cw, ch, patchSize));  // corners
    out.push_back(FaceSpaceModel::vectorizeRegion(faceGray, ox, 0, cw, ch, patchSize));
    out.push_back(FaceSpaceModel::vectorizeRegion(faceGray, 0, oy, cw, ch, patchSize));
    out.push_back(FaceSpaceModel::vectorizeRegion(faceGray, ox, oy, cw, ch, patchSize));
    return out;
}

std::vector<std::vector<double>> FaceVerifier::mineStageOneWindows(const Image& image, int patchSize,
                                                                   double stageOneThreshold) {
    std::vector<std::vector<double>> out;
    if (!image.isValid()) {
        return out;
    }
    const Image gray = (image.channels() == 1) ? image : toGrayscale(image);

    // Same stage-1 set-up as the detector defaults: 32x32 window, 3 upright templates plus
    // +/-10 degree copies gated at 0.35, pyramid factor 0.92, stride 4, ZNCC 0.55 / structure 0.45.
    std::vector<FaceTemplate> templates = FaceTemplate::getDefaultTemplates(32, 32);
    const size_t upright = templates.size();
    for (size_t i = 0; i < upright; ++i) {
        templates.push_back(FaceTemplate::rotated(templates[i], 10.0));
        templates.push_back(FaceTemplate::rotated(templates[i], -10.0));
    }
    const ImagePyramid pyramid = ImagePyramid::create(gray, 0.92, 32, 32);
    for (const auto& level : pyramid.levels()) {
        IntegralImage ii(level.image);
        const auto boxes = SlidingWindow::scanMultiTemplate(level.image, templates, 4, 4, stageOneThreshold,
                                                            &ii, 0.55, 0.45, upright, 0.35);
        for (const auto& b : boxes) {
            out.push_back(FaceSpaceModel::vectorizeRegion(level.image, b.x, b.y, b.width, b.height, patchSize));
        }
    }
    return out;
}

} // namespace fer
