#pragma once

#include "MatrixUtils.h"
#include <vector>
#include <string>
#include <memory>
#include <ostream>

namespace fer {

enum class PCAMethod {
    FEATURE_SPACE_COVARIANCE, ///< C = (1/M) * A * A^T (size D x D)
    SAMPLE_SPACE_GRAM         ///< L = A^T * A (size M x M, Turk & Pentland)
};

/**
 * @brief Results of Principal Component Analysis.
 */
struct PCAModel {
    int inputDimension{0};                 ///< D = W * H
    int numComponents{0};                  ///< K retained components
    int numTrainingSamples{0};             ///< M training images
    PCAMethod methodUsed;                  ///< Computational formulation used
    std::vector<double> meanVector;        ///< Mean image vector mu (size D)
    std::vector<double> eigenvalues;       ///< Top K eigenvalues lambda_1 >= ... >= lambda_K
    std::vector<std::vector<double>> eigenfaces; ///< Top K orthonormal eigenfaces u_k (each size D)
    std::vector<double> explainedVarianceRatio;  ///< Fraction of variance explained per component
    double totalVariance{0.0};             ///< Sum of all eigenvalues / trace of covariance

    /// Projects a single centered vector phi into K-dimensional eigenspace: omega_k = u_k^T * phi.
    std::vector<double> project(const std::vector<double>& centeredVector) const;

    /// Reconstructs centered vector from K-dimensional projection: phi_recon = sum(omega_k * u_k).
    std::vector<double> reconstructCentered(const std::vector<double>& projection) const;

    /// Full projection of raw image vector x: omega = project(x - mu).
    std::vector<double> projectRaw(const std::vector<double>& rawVector) const;

    /// Full reconstruction of raw image: x_recon = mu + reconstructCentered(omega).
    std::vector<double> reconstructRaw(const std::vector<double>& projection) const;

    /**
     * @brief Whitens an eigenspace projection by rescaling each axis by 1/sqrt(lambda_k).
     *
     * This is the classical eigenface "Mahalanobis-in-eigenspace" distance (Moghaddam &
     * Pentland, 1997), built directly on the Turk & Pentland (1991) formulation cited by
     * the reference paper (ref [7]). It equalizes the contribution of each eigenface so
     * that low-variance components are not swamped by the highest-variance ones, which
     * tends to sharpen nearest-neighbour classification in eigenspace. No new algorithm
     * family (e.g. neural network) is introduced; it is still a PCA/eigenface distance.
     */
    std::vector<double> whiten(const std::vector<double>& projection) const;

    /**
     * @brief Distance From Face Space (DFFS, Turk & Pentland 1991): how badly the K eigenfaces
     *        reconstruct this image, as an RMS pixel error. Small = "looks like the training faces".
     *        v4 reports it for every recognised face as a sanity check of the crop.
     */
    double distanceFromFaceSpace(const std::vector<double>& rawVector) const;

    void printSummary(std::ostream& os) const;
};

/**
 * @brief Principal Component Analysis (PCA) and Eigenfaces engine implemented from scratch in native C++17.
 *
 * Implements:
 *   - Mean face calculation and data centering
 *   - Dual matrix formulation: Feature-Space Covariance (D x D) vs Sample-Space Gram Matrix (M x M)
 *   - Custom Power Iteration with Hotelling's Deflation (fast for top K principal components)
 *   - Custom Cyclic Jacobi Eigendecomposition (exact full diagonalization)
 *   - Eigenvalue sorting and eigenvector normalization (L2 norm = 1.0)
 *   - Orthonormality verification: u_i^T * u_j = delta_ij
 */
class PCA {
public:
    /**
     * @brief Computes PCA from training feature vectors.
     *
     * @param trainingVectors Collection of M vectors, each of dimension D.
     * @param numComponents Number of principal components K to retain.
     * @param forceMethod Optional override to force specific matrix formulation.
     * @return PCAModel containing mean vector, eigenvalues, and eigenfaces.
     * @throws std::invalid_argument if samples are empty or dimensionally inconsistent.
     */
    static PCAModel fit(
        const std::vector<std::vector<double>>& trainingVectors,
        int numComponents,
        PCAMethod forceMethod = PCAMethod::FEATURE_SPACE_COVARIANCE
    );

    /**
     * @brief Calculates the sample mean vector: mu = (1/M) * sum(x_i).
     */
    static std::vector<double> calculateMean(
        const std::vector<std::vector<double>>& samples
    );

    /**
     * @brief Subtracts the mean vector from each sample: phi_i = x_i - mu.
     */
    static std::vector<std::vector<double>> centerData(
        const std::vector<std::vector<double>>& samples,
        const std::vector<double>& mean
    );

    /**
     * @brief Solves for the top K eigenvalues and eigenvectors of a real symmetric matrix
     *        using Power Iteration with Hotelling's Deflation.
     *
     * @param S Symmetric N x N matrix.
     * @param K Number of top eigenvalues/eigenvectors to extract.
     * @param maxIterations Maximum iterations per eigenvector (default: 300).
     * @param tolerance Convergence tolerance for Rayleigh quotient / eigenvector delta (default: 1e-8).
     * @param outEigenvalues Vector of K eigenvalues sorted descending.
     * @param outEigenvectors Matrix where each row is an orthonormal eigenvector.
     */
    static void solveEigenPowerIteration(
        const Matrix& S,
        int K,
        std::vector<double>& outEigenvalues,
        std::vector<std::vector<double>>& outEigenvectors,
        int maxIterations = 300,
        double tolerance = 1e-8
    );

    /**
     * @brief v4: top-K eigenpairs of a symmetric N x N matrix by SUBSPACE (block power) ITERATION
     *        with Rayleigh-Ritz, the solver PCA::fit now uses.
     *
     * Power iteration finds one eigenvector at a time and converges at rate lambda_{k+1}/lambda_k,
     * which is ~0.99 for the near-equal eigenvalue pairs that faces (and especially mirrored
     * faces) produce: it runs out of iterations and returns them mixed and out of order.
     * Subspace iteration moves p = K + 16 vectors together:
     *
     *   Z = S Q                  (one matrix-matrix product, cache friendly)
     *   H = Q^T Z                (p x p "projected" matrix)
     *   H = W diag(theta) W^T    (small problem: solved with solveEigenJacobi)
     *   Q = orthonormalise(Z W)  (Modified Gram-Schmidt)
     *
     * until the top-K Ritz values theta stop changing. The rate is lambda_{p+1}/lambda_k, which
     * no longer depends on gaps between the wanted eigenvalues, and theta comes out sorted.
     *
     * @param maxIterations Iteration cap (default 500).
     * @param tolerance Relative change of every wanted Ritz value (default 1e-11).
     */
    static void solveEigenSubspaceIteration(
        const Matrix& S,
        int K,
        std::vector<double>& outEigenvalues,
        std::vector<std::vector<double>>& outEigenvectors,
        int maxIterations = 500,
        double tolerance = 1e-11
    );

    /**
     * @brief Solves full eigensystem of a symmetric N x N matrix using Cyclic Jacobi Rotations.
     *
     * Guaranteed unconditional convergence for real symmetric matrices.
     *
     * @param S Symmetric N x N matrix.
     * @param outEigenvalues Vector of all N eigenvalues sorted descending.
     * @param outEigenvectors Matrix where each row is an orthonormal eigenvector.
     * @param maxSweeps Maximum full Jacobi sweeps (default: 50).
     * @param tolerance Convergence tolerance for off-diagonal Frobenius norm (default: 1e-10).
     */
    static void solveEigenJacobi(
        const Matrix& S,
        std::vector<double>& outEigenvalues,
        std::vector<std::vector<double>>& outEigenvectors,
        int maxSweeps = 50,
        double tolerance = 1e-10
    );
};

} // namespace fer
