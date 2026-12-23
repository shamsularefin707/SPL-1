#pragma once

#include "image/Image.h"
#include <iosfwd>
#include <string>
#include <vector>

namespace fer {

// d(x) = DIFS + eps^2 / rho   (Moghaddam & Pentland 1997)
class FaceSpaceModel {
public:
    FaceSpaceModel() = default;

    bool isValid() const noexcept { return patchSize_ > 0 && !eigenfaces_.empty(); }

    int patchSize() const noexcept { return patchSize_; }
    int numComponents() const noexcept { return static_cast<int>(eigenfaces_.size()); }
    int numTrainingSamples() const noexcept { return numTrainingSamples_; }
    double residualVariance() const noexcept { return rho_; }
    const std::vector<double>& eigenvalues() const noexcept { return eigenvalues_; }

    // 95% of held-out real faces fall below this (0 if not calibrated).
    double acceptanceDistance() const noexcept { return p95_; }
    double heldOutMedianDistance() const noexcept { return p50_; }

    void calibrate(const std::vector<Image>& heldOutFaces);

    static FaceSpaceModel train(const std::vector<Image>& faces, int patchSize, int numComponents);

    static FaceSpaceModel trainFromVectors(const std::vector<std::vector<double>>& vectors,
                                           int patchSize, int numComponents);

    static std::vector<double> vectorizeRegion(const Image& gray, int x, int y, int w, int h,
                                               int patchSize);

    double normalizedDistance(const std::vector<double>& patchVector) const;

    double normalizedDistance(const Image& gray, int x, int y, int w, int h) const;

    // -2 log p(x) / D = [ DIFS + DFFS / rho + sum_k log(lambda_k) + (D-K) log(rho) ] / D
    double negLogLikelihood(const std::vector<double>& patchVector) const;

    const std::vector<double>& mean() const noexcept { return mean_; }
    const std::vector<std::vector<double>>& eigenfaces() const noexcept { return eigenfaces_; }

    // Binary serialisation (little-endian doubles, magic header "FERFSM02").
    void save(const std::string& path) const;
    static FaceSpaceModel load(const std::string& path);

    void write(std::ostream& out) const;
    static FaceSpaceModel read(std::istream& in, const std::string& sourceNameForErrors);

private:
    int patchSize_{0};
    int numTrainingSamples_{0};
    double rho_{0.0};                          // Mean residual eigenvalue (lambda_{K+1..D})
    double p50_{0.0};                          // Held-out median d/D
    double p95_{0.0};                          // Held-out 95th-percentile d/D
    std::vector<double> mean_;                 // Psi (size D)
    std::vector<double> eigenvalues_;          // lambda_1 >= ... >= lambda_K
    std::vector<std::vector<double>> eigenfaces_; // u_1 ... u_K (orthonormal, size D)
};

} // namespace fer
