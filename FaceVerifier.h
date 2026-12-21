#pragma once

#include "FaceSpaceModel.h"
#include "image/Image.h"
#include <string>
#include <vector>

namespace fer {

/**
 * @brief Two-class eigenspace verifier: "is this window a face or not?"
 *
 * PURPOSE
 *   The one-class face-space distance (FaceSpaceModel) only asks "how far is this window from
 *   the face distribution?". Measured on real stage-1 windows it barely separates faces from
 *   background texture (AUC 0.65 on the dev set, 0.60 on the stress set): carved stone, bark
 *   and painted landscapes are just as close to face space as a real face. A detector needs
 *   to know what NON-faces look like too. This class learns a second eigenspace from real
 *   non-face windows and compares the two likelihoods (Sung & Poggio 1998 use the same
 *   face / non-face idea; Moghaddam & Pentland 1997 give the subspace density we use).
 *
 * MATHEMATICAL IDEA
 *   A PCA Gaussian ("eigenspace density") has K eigenvectors with eigenvalues lambda_k, plus an
 *   isotropic residual rho for the remaining D - K directions. Its negative log-likelihood
 *   (per dimension, 2*pi constant dropped) is
 *
 *       n(x) = [ sum_k w_k^2/lambda_k + eps^2/rho + sum_k log lambda_k + (D-K) log rho ] / D
 *
 *   (see FaceSpaceModel::negLogLikelihood).
 *     - Faces are one fairly compact cloud -> ONE eigenspace (the existing face model).
 *     - Non-faces are many unrelated clouds (brick, leaves, text, sky...) -> a MIXTURE of
 *       C eigenspaces: k-means splits the non-face vectors into C clusters and each cluster
 *       gets its own PCA (Sung & Poggio 1998 model both classes with such clusters).
 *       n_nonface(x) = -2/D * log( sum_c pi_c * exp(-D/2 * n_c(x)) )   (log-sum-exp).
 *
 *   The verifier score is the log-likelihood ratio
 *
 *       LLR(x) = n_nonface(x) - n_face(x)        (> 0: more face-like than background)
 *
 *   Measured window-level AUC (face vs background, stage-1 windows): one-class distance
 *   0.65 dev / 0.60 stress; single non-face eigenspace 0.90 / 0.77; 12-cluster mixture
 *   0.91 / 0.87. See docs/FACE_DETECTION.md section 2.13.
 *
 * TRAINING DATA (all real, nothing generated)
 *   face class    : FER2013 training faces (same model file as before: models/face_space.bin)
 *   nonface class : (a) "hard negatives": every window that passes detector stage 1 in the
 *                       non-face photographs of data/face_detection/negatives/ (textures,
 *                       architecture, objects; public-domain / CC images, see README there);
 *                   (b) "near misses": off-centre 60% sub-windows of FER2013 training faces
 *                       (top, bottom, and the four corners). They teach the verifier that half
 *                       a face (forehead + eyes, or mouth + chin) is NOT a well-framed face,
 *                       which keeps boxes from sliding onto a chin or a forehead.
 *   The dev, stress and held-out detection images are never used for training.
 *
 * COMPLEXITY
 *   Scoring one window: O(w*h) resampling + O((K_face + K_nonface) * D) projections.
 */
/**
 * @brief A mixture of C eigenspace Gaussians (used for the non-face class).
 *
 * Training: deterministic k-means (farthest-point initialisation, Lloyd iterations) splits the
 * vectors into C clusters; every cluster with enough members (> D) gets its own PCA model via
 * FaceSpaceModel::trainFromVectors; the mixing weight pi_c is the cluster's share of samples.
 */
class EigenspaceMixture {
public:
    EigenspaceMixture() = default;

    static EigenspaceMixture train(const std::vector<std::vector<double>>& vectors, int patchSize,
                                   int numClusters, int componentsPerCluster, int kMeansIterations = 15);

    bool isValid() const noexcept { return !components_.empty(); }
    int patchSize() const noexcept { return components_.empty() ? 0 : components_[0].patchSize(); }
    size_t numClusters() const noexcept { return components_.size(); }
    const std::vector<FaceSpaceModel>& components() const noexcept { return components_; }
    const std::vector<double>& weights() const noexcept { return weights_; }

    /// Per-dimension negative log-likelihood of the mixture (log-sum-exp over clusters).
    double negLogLikelihood(const std::vector<double>& x) const;

    /// Binary file: magic "FERNFM01", int32 C, then C x (double weight, FaceSpaceModel record).
    void save(const std::string& path) const;
    static EigenspaceMixture load(const std::string& path);

private:
    std::vector<FaceSpaceModel> components_;
    std::vector<double> weights_;
};

class FaceVerifier {
public:
    FaceVerifier() = default;
    FaceVerifier(FaceSpaceModel face, EigenspaceMixture nonFace);

    /// Loads both models. Throws std::runtime_error if either file is missing or corrupt.
    static FaceVerifier load(const std::string& faceModelPath, const std::string& nonFaceModelPath);

    /// True when both models are loaded and share the same patch size.
    bool isValid() const noexcept;

    int patchSize() const noexcept { return face_.patchSize(); }
    const FaceSpaceModel& faceModel() const noexcept { return face_; }
    const EigenspaceMixture& nonFaceModel() const noexcept { return nonFace_; }

    /// LLR of an already vectorised patch (FaceSpaceModel::vectorizeRegion output).
    double logLikelihoodRatio(const std::vector<double>& patchVector) const;

    /// LLR of the region (x, y, w, h) of a single-channel image.
    double logLikelihoodRatio(const Image& gray, int x, int y, int w, int h) const;

    // ---- training helpers (used by fer_train_face_space and by the unit tests) ----

    /**
     * @brief Off-centre 60% sub-windows of a face image ("near misses"), vectorised.
     *        Returns 6 vectors: top, bottom, top-left, top-right, bottom-left, bottom-right.
     */
    static std::vector<std::vector<double>> nearMissFragments(const Image& faceGray, int patchSize);

    /**
     * @brief Every window of a NON-FACE image that passes detector stage 1 (template ZNCC +
     *        Sinha structure over the image pyramid), vectorised. These are exactly the
     *        textures that fool stage 1, i.e. the "hard negatives" the verifier must learn.
     *        The caller may pass rotated copies of the photo (the detector scans rotated
     *        copies too, see FaceDetectionConfig::rollAngles).
     */
    static std::vector<std::vector<double>> mineStageOneWindows(const Image& image, int patchSize,
                                                                double stageOneThreshold);

private:
    FaceSpaceModel face_;
    EigenspaceMixture nonFace_;
};

} // namespace fer
