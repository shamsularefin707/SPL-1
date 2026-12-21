#include "FaceSpaceModel.h"
#include "expression/PCA.h"
#include "image/Grayscale.h"
#include "image/Histogram.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace fer {

namespace {
constexpr char kMagic[8] = {'F', 'E', 'R', 'F', 'S', 'M', '0', '2'};

void writeI32(std::ostream& out, int32_t v) { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
void writeF64(std::ostream& out, double v) { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
int32_t readI32(std::istream& in) {
    int32_t v = 0;
    in.read(reinterpret_cast<char*>(&v), sizeof(v));
    return v;
}
double readF64(std::istream& in) {
    double v = 0.0;
    in.read(reinterpret_cast<char*>(&v), sizeof(v));
    return v;
}
} // namespace

std::vector<double> FaceSpaceModel::vectorizeRegion(const Image& gray, int x, int y, int w, int h,
                                                    int patchSize) {
    if (!gray.isValid() || gray.channels() != 1) {
        throw std::invalid_argument("FaceSpaceModel::vectorizeRegion: needs a valid 1-channel image.");
    }
    if (w <= 0 || h <= 0 || patchSize <= 0) {
        throw std::invalid_argument("FaceSpaceModel::vectorizeRegion: non-positive region or patch size.");
    }
    const int S = patchSize;
    const int imgW = gray.width();
    const int imgH = gray.height();

    // 1. Area-average resample of the region to S x S.
    //    Output cell (i, j) covers the source rectangle [x + j*w/S, x + (j+1)*w/S) x (...).
    //    Every source pixel overlapping the cell contributes with its fractional overlap,
    //    so the result is a proper low-pass (anti-aliased) reduction for any region size,
    //    and bilinear-style interpolation for regions smaller than S (upsampling).
    Image patch(S, S, 1);
    const double sx = static_cast<double>(w) / S;
    const double sy = static_cast<double>(h) / S;
    for (int i = 0; i < S; ++i) {
        const double fy0 = y + i * sy;
        const double fy1 = fy0 + sy;
        for (int j = 0; j < S; ++j) {
            const double fx0 = x + j * sx;
            const double fx1 = fx0 + sx;
            double acc = 0.0;
            double area = 0.0;
            for (int py = static_cast<int>(std::floor(fy0)); py < static_cast<int>(std::ceil(fy1)); ++py) {
                const double oy = std::min<double>(py + 1, fy1) - std::max<double>(py, fy0);
                if (oy <= 0.0) continue;
                const int cy = std::clamp(py, 0, imgH - 1);
                for (int px = static_cast<int>(std::floor(fx0)); px < static_cast<int>(std::ceil(fx1)); ++px) {
                    const double ox = std::min<double>(px + 1, fx1) - std::max<double>(px, fx0);
                    if (ox <= 0.0) continue;
                    const int cx = std::clamp(px, 0, imgW - 1);
                    acc += ox * oy * gray.getPixelFast(cx, cy, 0);
                    area += ox * oy;
                }
            }
            const double v = (area > 0.0) ? acc / area : 0.0;
            patch.setPixelFast(j, i, 0, static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L)));
        }
    }

    // 2. Histogram equalisation (Module 1) removes global illumination / contrast differences,
    //    exactly as the paper's normalisation stage does for the recogniser.
    Image eq = equalizeHistogram(patch);

    // 3. Zero mean, unit L2 norm: the remaining gain/offset invariance.
    const size_t D = static_cast<size_t>(S) * S;
    std::vector<double> v(D);
    double mean = 0.0;
    for (size_t k = 0; k < D; ++k) {
        v[k] = eq.data()[k];
        mean += v[k];
    }
    mean /= static_cast<double>(D);
    double norm2 = 0.0;
    for (double& e : v) {
        e -= mean;
        norm2 += e * e;
    }
    if (norm2 > 1e-12) {
        const double inv = 1.0 / std::sqrt(norm2);
        for (double& e : v) e *= inv;
    }
    return v; // a perfectly flat patch stays the zero vector (maximally non-face-like)
}

FaceSpaceModel FaceSpaceModel::train(const std::vector<Image>& faces, int patchSize,
                                     int numComponents) {
    if (faces.empty()) {
        throw std::invalid_argument("FaceSpaceModel::train: no training faces supplied.");
    }
    if (patchSize < 4) {
        throw std::invalid_argument("FaceSpaceModel::train: invalid patchSize / numComponents.");
    }
    std::vector<std::vector<double>> vectors;
    vectors.reserve(faces.size());
    for (const auto& img : faces) {
        if (!img.isValid()) continue;
        Image g = (img.channels() == 1) ? img : toGrayscale(img);
        vectors.push_back(vectorizeRegion(g, 0, 0, g.width(), g.height(), patchSize));
    }
    return trainFromVectors(vectors, patchSize, numComponents);
}

FaceSpaceModel FaceSpaceModel::trainFromVectors(const std::vector<std::vector<double>>& vectors,
                                                int patchSize, int numComponents) {
    if (patchSize < 4 || numComponents < 1 || numComponents >= patchSize * patchSize) {
        throw std::invalid_argument("FaceSpaceModel::train: invalid patchSize / numComponents.");
    }
    if (vectors.size() <= static_cast<size_t>(patchSize * patchSize)) {
        // With M <= D the covariance is rank-deficient and rho (the residual variance) would
        // be estimated from a degenerate spectrum. Refuse rather than produce a bad model.
        throw std::invalid_argument("FaceSpaceModel::train: need more training faces than patch dimensions.");
    }
    for (const auto& v : vectors) {
        if (v.size() != static_cast<size_t>(patchSize * patchSize)) {
            throw std::invalid_argument("FaceSpaceModel::trainFromVectors: vector size != patchSize^2.");
        }
    }

    // M (thousands) >> D (400): the D x D feature-space covariance is the feasible formulation.
    PCAModel pca = PCA::fit(vectors, numComponents, PCAMethod::FEATURE_SPACE_COVARIANCE);

    FaceSpaceModel m;
    m.patchSize_ = patchSize;
    m.numTrainingSamples_ = static_cast<int>(vectors.size());
    m.mean_ = pca.meanVector;
    m.eigenvalues_ = pca.eigenvalues;
    m.eigenfaces_ = pca.eigenfaces;

    const int D = patchSize * patchSize;
    const int K = static_cast<int>(m.eigenvalues_.size());
    double retained = 0.0;
    for (double l : m.eigenvalues_) retained += l;
    m.rho_ = (pca.totalVariance - retained) / static_cast<double>(D - K);

    // Guard every divisor: a near-zero eigenvalue or rho would let one coordinate dominate d(x).
    const double floorVar = 1e-9 * std::max(1e-12, pca.totalVariance);
    m.rho_ = std::max(m.rho_, floorVar);
    for (double& l : m.eigenvalues_) l = std::max(l, floorVar);
    return m;
}

void FaceSpaceModel::calibrate(const std::vector<Image>& heldOutFaces) {
    if (!isValid()) {
        throw std::logic_error("FaceSpaceModel::calibrate: model not trained.");
    }
    std::vector<double> d;
    d.reserve(heldOutFaces.size());
    for (const auto& img : heldOutFaces) {
        if (!img.isValid()) continue;
        Image g = (img.channels() == 1) ? img : toGrayscale(img);
        d.push_back(normalizedDistance(g, 0, 0, g.width(), g.height()));
    }
    if (d.size() < 20) {
        throw std::invalid_argument("FaceSpaceModel::calibrate: need at least 20 held-out faces.");
    }
    std::sort(d.begin(), d.end());
    auto pct = [&](double q) {
        return d[std::min(d.size() - 1, static_cast<size_t>(q * static_cast<double>(d.size())))];
    };
    p50_ = pct(0.50);
    p95_ = pct(0.95);
}

double FaceSpaceModel::normalizedDistance(const std::vector<double>& x) const {
    if (!isValid()) {
        throw std::logic_error("FaceSpaceModel::normalizedDistance: model not trained/loaded.");
    }
    const size_t D = mean_.size();
    if (x.size() != D) {
        throw std::invalid_argument("FaceSpaceModel::normalizedDistance: vector size mismatch.");
    }
    std::vector<double> phi(D);
    double phiNorm2 = 0.0;
    for (size_t k = 0; k < D; ++k) {
        phi[k] = x[k] - mean_[k];
        phiNorm2 += phi[k] * phi[k];
    }
    double difs = 0.0;
    double projNorm2 = 0.0;
    for (size_t c = 0; c < eigenfaces_.size(); ++c) {
        const auto& u = eigenfaces_[c];
        double w = 0.0;
        for (size_t k = 0; k < D; ++k) w += u[k] * phi[k];
        difs += (w * w) / eigenvalues_[c];
        projNorm2 += w * w;
    }
    // Orthonormal eigenfaces: ||Phi - U U^T Phi||^2 = ||Phi||^2 - ||U^T Phi||^2.
    const double dffs = std::max(0.0, phiNorm2 - projNorm2);
    return (difs + dffs / rho_) / static_cast<double>(D);
}

double FaceSpaceModel::negLogLikelihood(const std::vector<double>& x) const {
    const double D = static_cast<double>(mean_.size());
    const double K = static_cast<double>(eigenvalues_.size());
    double logDet = (D - K) * std::log(rho_);
    for (double l : eigenvalues_) logDet += std::log(l);
    // normalizedDistance() = (DIFS + DFFS/rho) / D, so only the log-determinant is added.
    return normalizedDistance(x) + logDet / D;
}

double FaceSpaceModel::normalizedDistance(const Image& gray, int x, int y, int w, int h) const {
    return normalizedDistance(vectorizeRegion(gray, x, y, w, h, patchSize_));
}

void FaceSpaceModel::write(std::ostream& out) const {
    if (!isValid()) {
        throw std::logic_error("FaceSpaceModel::write: model is not valid.");
    }
    out.write(kMagic, sizeof(kMagic));
    const int32_t D = static_cast<int32_t>(mean_.size());
    writeI32(out, patchSize_);
    writeI32(out, static_cast<int32_t>(eigenfaces_.size()));
    writeI32(out, numTrainingSamples_);
    writeF64(out, rho_);
    writeF64(out, p50_);
    writeF64(out, p95_);
    for (int32_t k = 0; k < D; ++k) writeF64(out, mean_[k]);
    for (double l : eigenvalues_) writeF64(out, l);
    for (const auto& u : eigenfaces_) {
        for (int32_t k = 0; k < D; ++k) writeF64(out, u[k]);
    }
}

FaceSpaceModel FaceSpaceModel::read(std::istream& in, const std::string& source) {
    char magic[8];
    in.read(magic, sizeof(magic));
    if (!in || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
        throw std::runtime_error("FaceSpaceModel::load: bad magic header in " + source);
    }
    FaceSpaceModel m;
    m.patchSize_ = readI32(in);
    const int32_t K = readI32(in);
    m.numTrainingSamples_ = readI32(in);
    m.rho_ = readF64(in);
    m.p50_ = readF64(in);
    m.p95_ = readF64(in);
    if (!in || m.patchSize_ < 4 || m.patchSize_ > 256 || K < 1 || K >= m.patchSize_ * m.patchSize_ ||
        !(m.rho_ > 0.0)) {
        throw std::runtime_error("FaceSpaceModel::load: corrupt header in " + source);
    }
    const int32_t D = m.patchSize_ * m.patchSize_;
    m.mean_.resize(D);
    for (auto& v : m.mean_) v = readF64(in);
    m.eigenvalues_.resize(K);
    for (auto& v : m.eigenvalues_) v = readF64(in);
    m.eigenfaces_.assign(K, std::vector<double>(D));
    for (auto& u : m.eigenfaces_) {
        for (auto& v : u) v = readF64(in);
    }
    if (!in) {
        throw std::runtime_error("FaceSpaceModel::load: truncated file " + source);
    }
    for (double l : m.eigenvalues_) {
        if (!(l > 0.0)) throw std::runtime_error("FaceSpaceModel::load: non-positive eigenvalue in " + source);
    }
    return m;
}

void FaceSpaceModel::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("FaceSpaceModel::save: cannot open " + path);
    }
    write(out);
    if (!out) {
        throw std::runtime_error("FaceSpaceModel::save: write failed for " + path);
    }
}

FaceSpaceModel FaceSpaceModel::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("FaceSpaceModel::load: cannot open " + path);
    }
    return read(in, path);
}

} // namespace fer
