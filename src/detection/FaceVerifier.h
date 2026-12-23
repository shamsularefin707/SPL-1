#pragma once

#include "FaceSpaceModel.h"
#include "image/Image.h"
#include <string>
#include <vector>

namespace fer {

// LLR(x) = n_nonface(x) - n_face(x)        (> 0: more face-like than background)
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

    double negLogLikelihood(const std::vector<double>& x) const;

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

    static FaceVerifier load(const std::string& faceModelPath, const std::string& nonFaceModelPath);

    bool isValid() const noexcept;

    int patchSize() const noexcept { return face_.patchSize(); }
    const FaceSpaceModel& faceModel() const noexcept { return face_; }
    const EigenspaceMixture& nonFaceModel() const noexcept { return nonFace_; }

    double logLikelihoodRatio(const std::vector<double>& patchVector) const;

    double logLikelihoodRatio(const Image& gray, int x, int y, int w, int h) const;

    static std::vector<std::vector<double>> nearMissFragments(const Image& faceGray, int patchSize);

    static std::vector<std::vector<double>> mineStageOneWindows(const Image& image, int patchSize,
                                                                double stageOneThreshold);

private:
    FaceSpaceModel face_;
    EigenspaceMixture nonFace_;
};

} // namespace fer
