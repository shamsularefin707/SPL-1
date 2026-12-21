#pragma once

#include "image/Image.h"
#include <iosfwd>
#include <string>
#include <vector>

namespace fer {

/**
 * @brief Eigenface "face space" likelihood model used as the second (verification) stage
 *        of the face detector.
 *
 * PURPOSE
 *   The first detection stage (ZNCC against three hand-made synthetic templates + Sinha
 *   luminance rules) is cheap and has high recall, but it cannot tell a face from any
 *   textured patch that happens to have "dark blobs above a bright band" (carved stone,
 *   foliage, rocks). All of its downstream checks (eye pair, mirror symmetry, structure)
 *   are equally texture-blind. This model supplies the missing discriminative test,
 *   learned from REAL face images (the FER2013 training split) with the same PCA code the
 *   expression module uses.
 *
 * MATHEMATICAL IDEA  (Turk & Pentland 1991 §4; Moghaddam & Pentland 1997)
 *   Every S x S patch is turned into a contrast-normalised vector x (histogram equalised,
 *   zero mean, unit L2 norm).  With the face mean Psi, the top-K eigenfaces u_k and their
 *   eigenvalues lambda_k:
 *
 *       Phi     = x - Psi
 *       w_k     = u_k^T Phi                          (coordinates inside face space)
 *       eps^2   = ||Phi||^2 - sum_k w_k^2            (DFFS: distance FROM face space)
 *       DIFS    = sum_k w_k^2 / lambda_k             (Mahalanobis distance IN face space)
 *       rho     = (trace(C) - sum_k lambda_k) / (D - K)   (mean residual eigenvalue)
 *
 *       d(x)    = DIFS + eps^2 / rho                 (Moghaddam-Pentland distance)
 *
 *   d(x) is (up to constants) the negative log-likelihood of x under a Gaussian face model.
 *   For a genuine face drawn from the training distribution E[d] is about D, so the model
 *   reports the per-dimension value  d(x) / D  (~1 for a typical face, grows for non-faces).
 *
 *   Using only DFFS (Turk & Pentland's original test) is not enough: smooth, low-texture
 *   regions (a sofa, a wall) are reconstructed almost perfectly by the low-frequency
 *   eigenfaces. Such patches have a small DFFS, but they project to extreme,
 *   non-face-like coordinates, which the DIFS term penalises.
 *
 * INPUTS / OUTPUTS
 *   train(): grayscale face images (any size) -> model (mean, eigenfaces, eigenvalues, rho)
 *   normalizedDistance(): an image region -> d(x)/D  (>= 0, lower = more face-like)
 *
 * COMPLEXITY
 *   Training: O(M * D^2) for the covariance plus the power-iteration eigen solver
 *   (D = S*S = 400 for S = 20, so the D x D feature-space covariance is small).
 *   Scoring one region: O(w*h) resampling + O(D) equalisation + O(K*D) projection.
 *
 * IMPLEMENTATION DECISIONS
 *   - The patch is resampled by AREA AVERAGING (box filter), not point sampling, so a
 *     200-pixel face and a 32-pixel pyramid window give comparable 20 x 20 patches.
 *   - Histogram equalisation reuses fer::equalizeHistogram (Module 1).
 *   - Deterministic: training order is the sorted file order; no random sampling.
 */
class FaceSpaceModel {
public:
    FaceSpaceModel() = default;

    /// True once a model has been trained or loaded.
    bool isValid() const noexcept { return patchSize_ > 0 && !eigenfaces_.empty(); }

    int patchSize() const noexcept { return patchSize_; }
    int numComponents() const noexcept { return static_cast<int>(eigenfaces_.size()); }
    int numTrainingSamples() const noexcept { return numTrainingSamples_; }
    double residualVariance() const noexcept { return rho_; }
    const std::vector<double>& eigenvalues() const noexcept { return eigenvalues_; }

    /**
     * @brief Distance d/D below which 95% of HELD-OUT real faces fall (0 if not calibrated).
     *
     * Measured by calibrate() on real FER2013 faces that were NOT used to fit the PCA, so it
     * is an honest "how far can a genuine face be" bound, independent of any detection test
     * image. Used by the detector to vet weak-cluster rescues.
     */
    double acceptanceDistance() const noexcept { return p95_; }
    double heldOutMedianDistance() const noexcept { return p50_; }

    /// Computes the held-out distance percentiles (p50, p95) on faces not used for training.
    void calibrate(const std::vector<Image>& heldOutFaces);

    /**
     * @brief Trains the face space from real face images.
     * @param faces         Face images (1 or 3 channels; converted to grayscale).
     * @param patchSize     Side S of the normalised patch (D = S*S).
     * @param numComponents Number K of eigenfaces kept.
     */
    static FaceSpaceModel train(const std::vector<Image>& faces, int patchSize, int numComponents);

    /**
     * @brief Same as train(), but from vectors that were already produced by vectorizeRegion().
     *
     * Used for the NON-FACE model of the two-class verifier (see FaceVerifier.h): its samples
     * are windows cut out of larger images, not whole images, so they are vectorised by the
     * caller. The mathematics (mean, feature-space covariance, power iteration, rho) is
     * identical to the face model.
     */
    static FaceSpaceModel trainFromVectors(const std::vector<std::vector<double>>& vectors,
                                           int patchSize, int numComponents);

    /**
     * @brief Converts the region (x, y, w, h) of a single-channel image into the normalised
     *        D-vector used by the model (area resample -> equalise -> zero mean, unit norm).
     *        Regions partly outside the image are clamped to the border.
     */
    static std::vector<double> vectorizeRegion(const Image& gray, int x, int y, int w, int h,
                                               int patchSize);

    /// Per-dimension Moghaddam-Pentland distance d(x)/D of an already-vectorised patch.
    double normalizedDistance(const std::vector<double>& patchVector) const;

    /// Convenience: vectorise a region of a single-channel image and score it.
    double normalizedDistance(const Image& gray, int x, int y, int w, int h) const;

    /**
     * @brief Per-dimension negative log-likelihood of a vectorised patch under this model's
     *        Gaussian (constant 2*pi term dropped):
     *
     *            -2 log p(x) / D  =  [ DIFS + DFFS / rho + sum_k log(lambda_k) + (D-K) log(rho) ] / D
     *
     *        The two log terms are the log-determinant of the model covariance. They are
     *        constant for one model (so normalizedDistance() can ignore them) but they
     *        differ BETWEEN two models, so a likelihood ratio face-vs-non-face needs them.
     */
    double negLogLikelihood(const std::vector<double>& patchVector) const;

    /// Mean vector Psi (size D) — read-only access for visualisation and tests.
    const std::vector<double>& mean() const noexcept { return mean_; }
    /// Eigenfaces u_1..u_K (orthonormal, size D) — read-only access.
    const std::vector<std::vector<double>>& eigenfaces() const noexcept { return eigenfaces_; }

    /// Binary serialisation (little-endian doubles, magic header "FERFSM02").
    void save(const std::string& path) const;
    static FaceSpaceModel load(const std::string& path);

    /// Stream versions of save/load (used to store several models in one file, see FaceVerifier).
    void write(std::ostream& out) const;
    static FaceSpaceModel read(std::istream& in, const std::string& sourceNameForErrors);

private:
    int patchSize_{0};
    int numTrainingSamples_{0};
    double rho_{0.0};                          ///< Mean residual eigenvalue (lambda_{K+1..D})
    double p50_{0.0};                          ///< Held-out median d/D
    double p95_{0.0};                          ///< Held-out 95th-percentile d/D
    std::vector<double> mean_;                 ///< Psi (size D)
    std::vector<double> eigenvalues_;          ///< lambda_1 >= ... >= lambda_K
    std::vector<std::vector<double>> eigenfaces_; ///< u_1 ... u_K (orthonormal, size D)
};

} // namespace fer
