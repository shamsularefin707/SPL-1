#pragma once

#include "MatrixUtils.h"
#include <vector>
#include <string>
#include <memory>
#include <ostream>

namespace fer {

enum class PCAMethod {
    FEATURE_SPACE_COVARIANCE, // C = (1/M) * A * A^T (size D x D)
    SAMPLE_SPACE_GRAM         // L = A^T * A (size M x M, Turk & Pentland)
};

struct PCAModel {
    int inputDimension{0};                 // D = W * H
    int numComponents{0};                  // K retained components
    int numTrainingSamples{0};             // M training images
    PCAMethod methodUsed;
    std::vector<double> meanVector;        // Mean image vector mu (size D)
    std::vector<double> eigenvalues;       // Top K eigenvalues lambda_1 >= ... >= lambda_K
    std::vector<std::vector<double>> eigenfaces; // Top K orthonormal eigenfaces u_k (each size D)
    std::vector<double> explainedVarianceRatio;  // Fraction of variance explained per component
    double totalVariance{0.0};             // Sum of all eigenvalues / trace of covariance

    // Projects a single centered vector phi into K-dimensional eigenspace: omega_k = u_k^T * phi.
    std::vector<double> project(const std::vector<double>& centeredVector) const;

    std::vector<double> reconstructCentered(const std::vector<double>& projection) const;

    std::vector<double> projectRaw(const std::vector<double>& rawVector) const;

    std::vector<double> reconstructRaw(const std::vector<double>& projection) const;

    // Mahalanobis-in-eigenspace (Moghaddam & Pentland, 1997)
    std::vector<double> whiten(const std::vector<double>& projection) const;

    // Distance From Face Space (DFFS, Turk & Pentland 1991), as an RMS pixel error.
    double distanceFromFaceSpace(const std::vector<double>& rawVector) const;

    void printSummary(std::ostream& os) const;
};

class PCA {
public:
    static PCAModel fit(
        const std::vector<std::vector<double>>& trainingVectors,
        int numComponents,
        PCAMethod forceMethod = PCAMethod::FEATURE_SPACE_COVARIANCE
    );

    static std::vector<double> calculateMean(
        const std::vector<std::vector<double>>& samples
    );

    static std::vector<std::vector<double>> centerData(
        const std::vector<std::vector<double>>& samples,
        const std::vector<double>& mean
    );

    static void solveEigenPowerIteration(
        const Matrix& S,
        int K,
        std::vector<double>& outEigenvalues,
        std::vector<std::vector<double>>& outEigenvectors,
        int maxIterations = 300,
        double tolerance = 1e-8
    );

    // Subspace (block power) iteration with Rayleigh-Ritz.
    static void solveEigenSubspaceIteration(
        const Matrix& S,
        int K,
        std::vector<double>& outEigenvalues,
        std::vector<std::vector<double>>& outEigenvectors,
        int maxIterations = 500,
        double tolerance = 1e-11
    );

    static void solveEigenJacobi(
        const Matrix& S,
        std::vector<double>& outEigenvalues,
        std::vector<std::vector<double>>& outEigenvectors,
        int maxSweeps = 50,
        double tolerance = 1e-10
    );
};

} // namespace fer
