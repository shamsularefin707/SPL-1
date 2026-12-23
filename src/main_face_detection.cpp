#include "image/ImageProcessing.h"
#include "detection/FaceDetection.h"
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <filesystem>
#include <algorithm>

namespace fs = std::filesystem;

int main(int argc, char* argv[]) {
    std::cout << "========================================================\n";
    std::cout << "  FER Project: Module 2 (Face Detection Test Runner)\n";
    std::cout << "========================================================\n\n";

    std::string baseDataDir = "data/face_detection";
    std::string baseOutputDir = "test_output/face_detection";

    std::vector<fs::path> imagePaths;

    if (argc > 1) {
        fs::path p(argv[1]);
        if (fs::is_directory(p)) {
            baseDataDir = p.string();
            for (const auto& entry : fs::recursive_directory_iterator(p)) {
                if (entry.is_regular_file() && entry.path().extension() == ".bmp") {
                    imagePaths.push_back(entry.path());
                }
            }
        } else if (fs::exists(p)) {
            imagePaths.push_back(p);
        } else {
            std::cerr << "[ERROR]: File or directory not found: " << argv[1] << "\n";
            return 1;
        }
    } else {
        if (!fs::exists(baseDataDir)) {
            std::cerr << "[ERROR]: Test data directory not found: " << baseDataDir << "\n";
            return 1;
        }
        for (const auto& entry : fs::recursive_directory_iterator(baseDataDir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".bmp") {
                imagePaths.push_back(entry.path());
            }
        }
    }

    std::sort(imagePaths.begin(), imagePaths.end());

    if (imagePaths.empty()) {
        std::cerr << "[WARNING]: No BMP test images found under: " << baseDataDir << "\n";
        return 1;
    }

    fer::FaceDetectionConfig config;
    fer::FaceDetector detector(config);

    int imagesProcessed = 0;
    int imagesWithDetections = 0;
    int imagesWithNoDetections = 0;
    int totalDetections = 0;

    std::cout << "Loaded detector configuration:\n"
              << "  Pyramid scale factor: " << config.pyramidScaleFactor << "\n"
              << "  Window size:          " << config.windowWidth << " x " << config.windowHeight << "\n"
              << "  Stride:               " << config.strideX << " x " << config.strideY << "\n"
              << "  Similarity threshold: " << config.similarityThreshold << "\n"
              << "  NMS IoU threshold:    " << config.nmsThreshold << "\n\n";

    std::cout << "Processing " << imagePaths.size() << " test images...\n\n";

    for (const auto& imgPath : imagePaths) {
        imagesProcessed++;
        std::cout << "--------------------------------------------------------\n";
        std::cout << "Processing: " << imgPath.string() << "\n";

        try {
            fer::Image img = fer::ImageLoader::loadBMP(imgPath.string());
            std::cout << "  Dimensions: " << img.width() << " x " << img.height()
                      << " (" << img.channels() << " channels)\n";

            std::vector<fer::DetectionResult> detections = detector.detectFaces(img);
            int count = static_cast<int>(detections.size());
            std::cout << "  Detected faces: " << count << "\n";

            if (count > 0) {
                imagesWithDetections++;
                totalDetections += count;

                for (int i = 0; i < count; ++i) {
                    const auto& det = detections[i];
                    std::cout << "\n  Face " << (i + 1) << ":\n"
                              << "      x          = " << det.box.x << "\n"
                              << "      y          = " << det.box.y << "\n"
                              << "      width      = " << det.box.width << "\n"
                              << "      height     = " << det.box.height << "\n"
                              << std::fixed << std::setprecision(4)
                              << "      confidence = " << det.confidence << "\n"
                              << "      verifier   = " << det.verifierScore
                              << "   (face/non-face log-likelihood ratio)\n"
                              << std::setprecision(0)
                              << "      roll       = " << det.rollDegrees << " degrees\n";
                }
            } else {
                imagesWithNoDetections++;
            }

            // upright faces as green boxes, tilted faces as a rotated rectangle
            std::vector<fer::BoundingBox> uprightBoxes;
            for (const auto& d : detections) {
                if (d.rollDegrees == 0.0) uprightBoxes.push_back(d.box);
            }
            fer::Image annotated = fer::drawBoundingBoxes(img, uprightBoxes, 0, 255, 0, 3);
            for (const auto& d : detections) {
                if (d.rollDegrees == 0.0) continue;
                fer::drawRotatedRect(annotated, d.box.x + 0.5 * d.box.width, d.box.y + 0.5 * d.box.height,
                                     d.faceWidth, d.faceHeight, d.rollDegrees, 255, 140, 0, 3);
            }

            fs::path relPath;
            if (fs::exists(baseDataDir) && imgPath.string().find(baseDataDir) == 0) {
                relPath = fs::relative(imgPath, baseDataDir);
            } else {
                relPath = imgPath.filename();
            }

            fs::path outSubDir = fs::path(baseOutputDir) / relPath.parent_path();
            fs::create_directories(outSubDir);

            std::string stem = imgPath.stem().string();
            fs::path finalOutFile = outSubDir / (stem + "_detected.bmp");

            fer::ImageLoader::saveBMP(finalOutFile.string(), annotated);
            std::cout << "\n  Saved annotated image: " << finalOutFile.string() << "\n";

        } catch (const std::exception& ex) {
            std::cerr << "  [ERROR processing " << imgPath.string() << "]: " << ex.what() << "\n";
        }
    }

    std::cout << "\n========================================\n";
    std::cout << "FACE DETECTION TEST SUMMARY\n";
    std::cout << "========================================\n\n";
    std::cout << "Images processed: " << imagesProcessed << "\n";
    std::cout << "Images with detections: " << imagesWithDetections << "\n";
    std::cout << "Images with no detections: " << imagesWithNoDetections << "\n";
    std::cout << "Total detections: " << totalDetections << "\n\n";
    std::cout << "Output directory:\n" << baseOutputDir << "/\n";
    std::cout << "========================================\n";

    return 0;
}
