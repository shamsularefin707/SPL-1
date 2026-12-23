// Usage:  fer_train_face_space [trainDir] [outputModel] [patchSize] [numComponents]
//                              [negativesDir] [nonFaceModel] [nonFaceClusters] [nonFaceComponents]
// Every 10th file is held out from the PCA fit and used only to calibrate the distance
// percentiles stored in the model.

#include "detection/FaceSpaceModel.h"
#include "detection/FaceVerifier.h"
#include "image/Grayscale.h"
#include "image/Rotate.h"
#include "image/ImageLoader.h"
#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <random>
#include <vector>

namespace fs = std::filesystem;

int main(int argc, char* argv[]) {
    const std::string trainDir = (argc > 1) ? argv[1] : "data/expression_recognition/train";
    const std::string outPath = (argc > 2) ? argv[2] : "models/face_space.bin";
    const int patchSize = (argc > 3) ? std::stoi(argv[3]) : 20;
    const int numComponents = (argc > 4) ? std::stoi(argv[4]) : 40;
    const std::string negativesDir = (argc > 5) ? argv[5] : "data/face_detection/negatives";
    const std::string nonFaceOut = (argc > 6) ? argv[6] : "models/nonface_space.bin";
    const int nonFaceClusters = (argc > 7) ? std::stoi(argv[7]) : 12;
    const int nonFaceComponents = (argc > 8) ? std::stoi(argv[8]) : 8;

    std::cout << "=== Face-space (eigenface) model trainer for face detection ===\n"
              << "  training directory: " << trainDir << "\n"
              << "  output model:       " << outPath << "\n"
              << "  patch size:         " << patchSize << " x " << patchSize << "\n"
              << "  eigenfaces (K):     " << numComponents << "\n\n";

    if (!fs::is_directory(trainDir)) {
        std::cerr << "[ERROR] Training directory not found: " << trainDir << "\n"
                  << "        Supply the real FER2013 BMP training split; no data is generated.\n";
        return 1;
    }

    std::vector<fs::path> files;
    for (const auto& e : fs::recursive_directory_iterator(trainDir)) {
        if (e.is_regular_file() && e.path().extension() == ".bmp") files.push_back(e.path());
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
        std::cerr << "[ERROR] No .bmp files under " << trainDir << "\n";
        return 1;
    }

    std::vector<fer::Image> faces;
    std::vector<fer::Image> heldOut;
    faces.reserve(files.size());
    int failed = 0;
    for (size_t i = 0; i < files.size(); ++i) {
        try {
            fer::Image img = fer::ImageLoader::loadBMP(files[i].string());
            if (img.width() != 48 || img.height() != 48) {
                // Not a FER-2013 face (e.g. a photo dropped into a class folder): never train on it.
                ++failed;
                std::cerr << "  [skip, not 48x48] " << files[i].string() << "\n";
                continue;
            }
            (i % 10 == 0 ? heldOut : faces).push_back(std::move(img));
        } catch (const std::exception& ex) {
            ++failed;
            std::cerr << "  [skip] " << files[i].string() << ": " << ex.what() << "\n";
        }
    }
    std::cout << "Loaded " << faces.size() << " PCA faces + " << heldOut.size()
              << " held-out calibration faces (" << failed << " unreadable).\n";

    try {
        if (!fs::is_directory(negativesDir)) {
            std::cerr << "[ERROR] Negatives directory not found: " << negativesDir << "\n"
                      << "        It must contain real photographs WITHOUT faces.\n";
            return 1;
        }
        std::vector<fs::path> negFiles;
        for (const auto& e : fs::recursive_directory_iterator(negativesDir)) {
            if (e.is_regular_file() && e.path().extension() == ".bmp") negFiles.push_back(e.path());
        }
        std::sort(negFiles.begin(), negFiles.end());

        if (negFiles.size() < 2 || faces.empty() || heldOut.empty()) {
            std::cerr << "[ERROR] Need usable training and calibration faces and at least two negative BMPs.\n";
            return 1;
        }
        std::cout << "Negative photos: " << negFiles.size() << "\n";
        fer::FaceSpaceModel model = fer::FaceSpaceModel::train(faces, patchSize, numComponents);
        model.calibrate(heldOut);
        if (fs::path(outPath).has_parent_path()) fs::create_directories(fs::path(outPath).parent_path());

        const auto& ev = model.eigenvalues();
        double retained = 0.0;
        for (double l : ev) retained += l;
        const int D = patchSize * patchSize;
        const double total = retained + model.residualVariance() * (D - static_cast<int>(ev.size()));
        std::cout << std::fixed << std::setprecision(6)
                  << "Samples used:          " << model.numTrainingSamples() << "\n"
                  << "lambda_1 / lambda_K:   " << ev.front() << " / " << ev.back() << "\n"
                  << "rho (mean residual):   " << model.residualVariance() << "\n"
                  << std::setprecision(2)
                  << "Variance retained:     " << (100.0 * retained / total) << " %\n"
                  << std::setprecision(3)
                  << "Held-out d/D median:   " << model.heldOutMedianDistance() << "\n"
                  << "Held-out d/D p95:      " << model.acceptanceDistance()
                  << "  (rescue acceptance bound)\n"
                  << "Face model destination: " << outPath << "\n";

        std::cout << "\n=== Non-face model ===\n  negatives directory: " << negativesDir
                  << "\n  output model:        " << nonFaceOut
                  << "\n  clusters (C):        " << nonFaceClusters
                  << "\n  eigenvectors / cluster: " << nonFaceComponents << "\n";
        std::vector<std::vector<double>> nonFace, nonFaceHeldOut;
        // Hard negatives: stage-1 survivors in non-face photographs.
        // Keep each photo and all its rotations in one split.
        size_t counter = 0;
        std::mt19937 rng(1732);
        constexpr size_t maxPerPhoto = 48;
        for (const auto& f : negFiles) {
            const fer::Image photo = fer::ImageLoader::loadBMP(f.string());
            auto& split = (counter++ % 5 == 0) ? nonFaceHeldOut : nonFace;
            const size_t start = split.size();
            size_t n = 0;
            for (double angle : {0.0, -20.0, 20.0}) {
                fer::Image view = photo;
                if (angle != 0.0) {
                    const auto frame = fer::RotationFrame::make(photo.width(), photo.height(), angle);
                    fer::Image mask;
                    view = fer::rotateImage(photo, frame, 128, &mask);
                }
                const auto wins = fer::FaceVerifier::mineStageOneWindows(view, patchSize, 0.40);
                // Reservoir sampling gives every window the same chance across all views.
                for (const auto& v : wins) {
                    ++n;
                    if (n <= maxPerPhoto) split.push_back(v);
                    else {
                        const auto index = std::uniform_int_distribution<size_t>(0, n - 1)(rng);
                        if (index < maxPerPhoto) split[start + index] = v;
                    }
                }
            }
            std::cout << "  " << std::left << std::setw(28) << f.filename().string() << std::right
                      << n << " stage-1 windows (3 views)\n";
        }
        const size_t hard = nonFace.size();
        if (!hard || nonFaceHeldOut.empty()) {
            std::cerr << "[ERROR] No hard negatives in one split. Supply more diverse photos.\n";
            return 1;
        }
        // Near misses: off-centre 60% fragments of every 4th training face.
        for (size_t i = 0; i < faces.size(); i += 4) {
            const fer::Image g = (faces[i].channels() == 1) ? faces[i] : fer::toGrayscale(faces[i]);
            for (auto& v : fer::FaceVerifier::nearMissFragments(g, patchSize)) nonFace.push_back(std::move(v));
        }
        std::cout << "Non-face training vectors: " << nonFace.size() << " (" << hard << " hard negatives + "
                  << (nonFace.size() - hard) << " near-miss fragments), " << nonFaceHeldOut.size()
                  << " held-out hard negatives\n";

        fer::EigenspaceMixture nonFaceModel =
            fer::EigenspaceMixture::train(nonFace, patchSize, nonFaceClusters, nonFaceComponents);
        std::cout << "Non-face mixture: " << nonFaceModel.numClusters() << " clusters, weights:";
        for (double w : nonFaceModel.weights()) std::cout << " " << std::setprecision(3) << w;
        std::cout << "\n";
        if (fs::path(nonFaceOut).has_parent_path()) fs::create_directories(fs::path(nonFaceOut).parent_path());
        nonFaceModel.save(nonFaceOut);
        model.save(outPath);

        fer::FaceVerifier verifier(model, nonFaceModel);
        std::vector<double> faceLlr, negLlr;
        for (const auto& img : heldOut) {
            const fer::Image g = (img.channels() == 1) ? img : fer::toGrayscale(img);
            faceLlr.push_back(verifier.logLikelihoodRatio(g, 0, 0, g.width(), g.height()));
        }
        for (const auto& v : nonFaceHeldOut) negLlr.push_back(verifier.logLikelihoodRatio(v));
        std::sort(faceLlr.begin(), faceLlr.end());
        std::sort(negLlr.begin(), negLlr.end());
        auto above = [](const std::vector<double>& v, double t) {
            return v.empty() ? 0.0
                             : static_cast<double>(v.end() - std::lower_bound(v.begin(), v.end(), t)) / v.size();
        };
        std::cout << std::setprecision(3) << "Held-out LLR  (face median " << faceLlr[faceLlr.size() / 2]
                  << ", non-face median " << (negLlr.empty() ? 0.0 : negLlr[negLlr.size() / 2]) << ")\n";
        for (double t : {0.0, 0.1, 0.2, 0.25, 0.50}) {
            std::cout << "  LLR >= " << std::setw(5) << t << " : faces kept " << std::setw(6)
                      << 100.0 * above(faceLlr, t) << " %   non-faces kept " << std::setw(6)
                      << 100.0 * above(negLlr, t) << " %\n";
        }
        std::cout << "Saved non-face model to " << nonFaceOut << "\n";
    } catch (const std::exception& ex) {
        std::cerr << "[ERROR] Training failed: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
