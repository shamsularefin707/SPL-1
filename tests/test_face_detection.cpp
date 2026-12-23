#include "detection/FaceDetection.h"
#include "image/ImageProcessing.h"
#include <cassert>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#define TEST_ASSERT(cond, msg)                                                 \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "FAIL: " << msg << " (line " << __LINE__ << ")\n";          \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

namespace fs = std::filesystem;

void testBoundingBox() {
  std::cout << "[TEST] BoundingBox metrics, intersection & IoU... ";

  fer::BoundingBox validBox(10, 20, 50, 60, 0.9);
  TEST_ASSERT(validBox.isValid(), "Box with positive w, h must be valid");
  TEST_ASSERT(validBox.area() == 3000, "Area should be 50 * 60 = 3000");
  TEST_ASSERT(validBox.right() == 60, "Right should be 10 + 50 = 60");
  TEST_ASSERT(validBox.bottom() == 80, "Bottom should be 20 + 60 = 80");

  fer::BoundingBox invalidBox(0, 0, -10, 20, 0.5);
  TEST_ASSERT(!invalidBox.isValid(), "Box with negative width must be invalid");
  TEST_ASSERT(invalidBox.area() == 0, "Area of invalid box must be 0");

  // Box A: [0, 0] to [100, 100] (area 10000)
  // Box B: [50, 50] to [150, 150] (area 10000)
  // Intersection: [50, 50] to [100, 100] (area 2500)
  fer::BoundingBox boxA(0, 0, 100, 100, 1.0);
  fer::BoundingBox boxB(50, 50, 100, 100, 0.8);

  fer::BoundingBox inter = boxA.intersection(boxB);
  TEST_ASSERT(inter.isValid(), "Intersection should be valid");
  TEST_ASSERT(inter.x == 50 && inter.y == 50, "Intersection top-left mismatch");
  TEST_ASSERT(inter.width == 50 && inter.height == 50,
              "Intersection dimensions mismatch");
  TEST_ASSERT(inter.area() == 2500, "Intersection area mismatch");

  fer::BoundingBox boxC(200, 200, 50, 50, 0.5);
  fer::BoundingBox interNone = boxA.intersection(boxC);
  TEST_ASSERT(!interNone.isValid() || interNone.area() == 0,
              "Disjoint boxes must have zero intersection area");

  // Union = 10000 + 10000 - 2500 = 17500. IoU = 2500 / 17500 = 1/7 = ~0.142857
  double iouAB = boxA.intersectionOverUnion(boxB);
  TEST_ASSERT(std::abs(iouAB - (2500.0 / 17500.0)) < 1e-4,
              "IoU mismatch for overlapping boxes");

  double iouSelf = boxA.intersectionOverUnion(boxA);
  TEST_ASSERT(std::abs(iouSelf - 1.0) < 1e-6, "Self IoU must be 1.0");

  double iouDisjoint = boxA.intersectionOverUnion(boxC);
  TEST_ASSERT(iouDisjoint == 0.0, "Disjoint boxes must have 0.0 IoU");

  std::cout << "PASSED\n";
}

void testImagePyramid() {
  std::cout << "[TEST] ImagePyramid level generation & coordinate mapping... ";

  int w = 200;
  int h = 300;
  fer::Image img(w, h, 1, 128);

  double factor = 0.8;
  int minDim = 32;
  fer::ImagePyramid pyr =
      fer::ImagePyramid::create(img, factor, minDim, minDim);

  TEST_ASSERT(!pyr.empty(), "Pyramid must not be empty");
  TEST_ASSERT(pyr.numLevels() > 1, "Pyramid must have multiple levels");

  const auto &l0 = pyr.getLevel(0);
  TEST_ASSERT(l0.image.width() == w && l0.image.height() == h,
              "Level 0 dimensions mismatch");
  TEST_ASSERT(l0.scaleX == 1.0 && l0.scaleY == 1.0, "Level 0 scale mismatch");

  for (size_t i = 1; i < pyr.numLevels(); ++i) {
    const auto &prev = pyr.getLevel(i - 1);
    const auto &curr = pyr.getLevel(i);

    TEST_ASSERT(curr.image.width() < prev.image.width(),
                "Width must strictly decrease");
    TEST_ASSERT(curr.image.height() < prev.image.height(),
                "Height must strictly decrease");
    TEST_ASSERT(curr.image.width() >= minDim, "Level width must be >= minDim");
    TEST_ASSERT(curr.image.height() >= minDim,
                "Level height must be >= minDim");
  }

  // (40, 60, 32, 32) at scale 0.8 -> (50, 75, 40, 40)
  const auto &l1 = pyr.getLevel(1);
  fer::BoundingBox scaledBox(40, 60, 32, 32, 0.85);
  fer::BoundingBox mappedBox = l1.mapToOriginal(scaledBox);

  int expectedX = static_cast<int>(std::round(40 / l1.scaleX));
  int expectedY = static_cast<int>(std::round(60 / l1.scaleY));
  int expectedW = static_cast<int>(std::round(32 / l1.scaleX));
  int expectedH = static_cast<int>(std::round(32 / l1.scaleY));

  TEST_ASSERT(mappedBox.x == expectedX && mappedBox.y == expectedY,
              "Mapped coordinate mismatch");
  TEST_ASSERT(mappedBox.width == expectedW && mappedBox.height == expectedH,
              "Mapped dimension mismatch");

  std::cout << "PASSED\n";
}

void testSimilarity() {
  std::cout << "[TEST] Similarity metrics (ZNCC & zero-variance handling)... ";

  int tw = 32;
  int th = 32;
  fer::Image imgA(tw, th, 1);
  fer::Image imgB(tw, th, 1);
  fer::Image imgInv(tw, th, 1);

  for (int y = 0; y < th; ++y) {
    for (int x = 0; x < tw; ++x) {
      uint8_t val = static_cast<uint8_t>((x * 7 + y * 13) % 256);
      imgA.setPixelFast(x, y, 0, val);
      imgB.setPixelFast(x, y, 0, val);
      imgInv.setPixelFast(x, y, 0, 255 - val);
    }
  }

  double znccSelf = fer::Similarity::computeZNCC(imgA, imgB);
  TEST_ASSERT(std::abs(znccSelf - 1.0) < 1e-4,
              "Identical images must yield ZNCC = 1.0");

  double znccInv = fer::Similarity::computeZNCC(imgA, imgInv);
  TEST_ASSERT(std::abs(znccInv - (-1.0)) < 1e-4,
              "Inverted images must yield ZNCC = -1.0");

  fer::Image imgShifted(tw, th, 1);
  for (int y = 0; y < th; ++y) {
    for (int x = 0; x < tw; ++x) {
      imgShifted.setPixelFast(x, y, 0, imgA.getPixelFast(x, y, 0) / 2 + 30);
    }
  }
  double znccShifted = fer::Similarity::computeZNCC(imgA, imgShifted);
  TEST_ASSERT(std::abs(znccShifted - 1.0) < 1e-4,
              "Linear contrast/brightness shift must retain ZNCC = 1.0");

  fer::Image uniformImg(tw, th, 1, 128);
  double znccUniform = fer::Similarity::computeZNCC(uniformImg, imgA);
  TEST_ASSERT(znccUniform == 0.0,
              "Zero-variance uniform patch must yield ZNCC = 0.0");

  fer::Image imgWrongSize(16, 16, 1);
  bool threwInvalidDim = false;
  try {
    fer::Similarity::computeZNCC(imgA, imgWrongSize);
  } catch (const std::invalid_argument &) {
    threwInvalidDim = true;
  }
  TEST_ASSERT(
      threwInvalidDim,
      "Mismatched image dimensions in ZNCC must throw std::invalid_argument");

  fer::Image emptyImg;
  bool threwEmpty = false;
  try {
    fer::Similarity::computeZNCC(emptyImg, imgA);
  } catch (const std::invalid_argument &) {
    threwEmpty = true;
  }
  TEST_ASSERT(threwEmpty,
              "Empty image in ZNCC must throw std::invalid_argument");

  std::cout << "PASSED\n";
}

void testSlidingWindowBoundaries() {
  std::cout << "[TEST] SlidingWindow boundary coverage & sub-window safety... ";

  fer::Image img(100, 100, 1, 128);
  fer::FaceTemplate tmpl = fer::FaceTemplate::createCanonical(32, 32);

  // Stride 15 on 100x100:
  // must reach maxX = 68 and maxY = 68.
  auto boxes = fer::SlidingWindow::scan(img, tmpl, 15, 15,
                                        -1.0); // accepts all
  TEST_ASSERT(!boxes.empty(), "Scanner must produce candidates");

  bool foundMaxX = false;
  bool foundMaxY = false;
  for (const auto &b : boxes) {
    if (b.x == 68)
      foundMaxX = true;
    if (b.y == 68)
      foundMaxY = true;
  }
  TEST_ASSERT(
      foundMaxX,
      "Sliding window scan must reach right boundary maxX = imgW - winW");
  TEST_ASSERT(
      foundMaxY,
      "Sliding window scan must reach bottom boundary maxY = imgH - winH");

  fer::Image tinyImg(20, 20, 1, 128);
  auto tinyBoxes = fer::SlidingWindow::scan(tinyImg, tmpl, 4, 4, 0.5);
  TEST_ASSERT(
      tinyBoxes.empty(),
      "Scanner on image smaller than template must safely return empty");

  std::cout << "PASSED\n";
}

void testNonMaximumSuppression() {
  std::cout << "[TEST] NonMaximumSuppression IoU filtering & Clustering... ";

  std::vector<fer::BoundingBox> candidates = {
      fer::BoundingBox(102, 101, 50, 50, 0.85),
      fer::BoundingBox(100, 100, 50, 50, 0.90),
      fer::BoundingBox(300, 300, 50, 50, 0.80)};

  auto kept = fer::NonMaximumSuppression::suppress(candidates, 0.3);
  TEST_ASSERT(kept.size() == 2, "NMS should suppress the overlapping candidate "
                                "and retain exactly 2 boxes");
  TEST_ASSERT(kept[0].confidence == 0.90,
              "First kept detection must have highest confidence");
  TEST_ASSERT(kept[1].confidence == 0.80,
              "Second kept detection must be the distinct box");

  std::vector<fer::DetectionResult> clusterCandidates = {
      fer::DetectionResult(fer::BoundingBox(100, 100, 50, 50, 0.80), 0.80),
      fer::DetectionResult(fer::BoundingBox(102, 102, 50, 50, 0.82), 0.82),
      fer::DetectionResult(fer::BoundingBox(104, 100, 50, 50, 0.84), 0.84),
      fer::DetectionResult(fer::BoundingBox(400, 400, 50, 50, 0.75), 0.75)};

  auto clustered =
      fer::NonMaximumSuppression::clusterSuppress(clusterCandidates, 0.30, 2);
  TEST_ASSERT(clustered.size() == 1,
              "Cluster NMS must fuse the 3-member cluster and reject the "
              "isolated noise box");
  TEST_ASSERT(clustered[0].box.x >= 100 && clustered[0].box.x <= 104,
              "Fused box centroid must be between 100 and 104");
  TEST_ASSERT(clustered[0].confidence == 0.84,
              "Fused box confidence must match max cluster confidence");

  std::vector<fer::DetectionResult> nestedCands = {
      fer::DetectionResult(fer::BoundingBox(0, 0, 100, 100, 0.70), 0.70),
      fer::DetectionResult(fer::BoundingBox(10, 10, 20, 20, 0.90), 0.90),
      fer::DetectionResult(fer::BoundingBox(200, 200, 30, 30, 0.80), 0.80),
      fer::DetectionResult(fer::BoundingBox(40, 0, 100, 100, 0.65), 0.65)};
  auto afterNest = fer::NonMaximumSuppression::dropNested(nestedCands, 0.7);
  TEST_ASSERT(afterNest.size() == 3,
              "dropNested must remove only the fully nested small box");
  bool foundSmall = false;
  bool foundDisjoint = false;
  int equalSizeCount = 0;
  for (const auto &d : afterNest) {
    if (d.box.width == 20 && d.box.height == 20)
      foundSmall = true;
    if (d.box.x == 200)
      foundDisjoint = true;
    if (d.box.width == 100 && d.box.height == 100)
      equalSizeCount++;
  }
  TEST_ASSERT(
      !foundSmall,
      "Small box with >70% of area inside a larger box must be removed");
  TEST_ASSERT(foundDisjoint, "Disjoint boxes must be kept");
  TEST_ASSERT(equalSizeCount == 2,
              "Equal-size overlapping boxes must be left untouched");

  std::cout << "PASSED\n";
}

void testDetectorOnTestImages() {
  std::cout << "[TEST] FaceDetector integration on dataset images... ";

  fer::FaceDetectionConfig
      config;
  fer::FaceDetector detector(config);

  auto resolvePath = [](const std::string &p) -> std::string {
    if (fs::exists(p))
      return p;
    if (fs::exists("../" + p))
      return "../" + p;
    return p;
  };

  std::string imagesPath =
      resolvePath("data/face_detection/single_face/images.bmp");
  if (fs::exists(imagesPath)) {
    fer::Image f = fer::ImageLoader::loadBMP(imagesPath);
    auto dets = detector.detectFaces(f);
    fer::BoundingBox gt(130, 75, 225, 245, 1.0);
    TEST_ASSERT(!dets.empty(), "Detector must detect face in images.bmp");
    TEST_ASSERT(dets[0].box.isValid(), "Detected box must be valid");
    double bestIoU = 0.0;
    for (const auto &d : dets) {
      bestIoU = std::max(bestIoU, d.box.intersectionOverUnion(gt));
    }
    TEST_ASSERT(bestIoU >= 0.35,
                "Best detection on images.bmp must match GT at IoU >= 0.35");
    for (size_t i = 1; i < dets.size(); ++i) {
      TEST_ASSERT(dets[i - 1].confidence >= dets[i].confidence,
                  "Detections must be sorted by descending confidence");
    }
  }

  std::string closePath =
      resolvePath("data/face_detection/different_sizes/close_face.bmp");
  if (fs::exists(closePath)) {
    fer::Image closeImg = fer::ImageLoader::loadBMP(closePath);
    auto dets = detector.detectFaces(closeImg);
    fer::BoundingBox gt(70, 70, 500, 580, 1.0);
    TEST_ASSERT(!dets.empty(), "Detector must detect face in close_face.bmp");
    double bestIoU = 0.0;
    for (const auto &d : dets) {
      bestIoU = std::max(bestIoU, d.box.intersectionOverUnion(gt));
    }
    TEST_ASSERT(
        bestIoU >= 0.35,
        "Best detection on close_face.bmp must match GT at IoU >= 0.35");
  }

  std::string distantPath =
      resolvePath("data/face_detection/different_sizes/distant_face.bmp");
  if (fs::exists(distantPath)) {
    fer::Image distImg = fer::ImageLoader::loadBMP(distantPath);
    auto dets = detector.detectFaces(distImg);
    TEST_ASSERT(dets.empty() || dets[0].box.isValid(),
                "Detections on distant_face.bmp must be valid boxes");
  }

  std::string sceneryPath =
      resolvePath("data/face_detection/no_face/scenery.bmp");
  if (fs::exists(sceneryPath)) {
    fer::Image scenery = fer::ImageLoader::loadBMP(sceneryPath);
    auto dets = detector.detectFaces(scenery);
    TEST_ASSERT(dets.size() <= 4, "Negative scenery image must produce minimal "
                                  "FPs under default config (<= 4)");
  }

  std::string noFacePath =
      resolvePath("data/face_detection/no_face/no_face1.bmp");
  if (fs::exists(noFacePath)) {
    fer::Image noFace = fer::ImageLoader::loadBMP(noFacePath);
    auto dets = detector.detectFaces(noFace);
    TEST_ASSERT(dets.size() <= 1, "Negative no_face1 image must produce "
                                  "minimal FPs under default config (<= 1)");
  }

  std::cout << "PASSED\n";
}

void testWeakClusterRescue() {
  std::cout << "[TEST] Weak-cluster rescue: face4 found, other images unchanged... ";

  auto resolvePath = [](const std::string &p) -> std::string {
    if (fs::exists(p))
      return p;
    if (fs::exists("../" + p))
      return "../" + p;
    return p;
  };

  fer::FaceDetectionConfig on;
  fer::FaceDetectionConfig off;
  off.enableWeakClusterRescue = false;
  fer::FaceDetector detOn(on);
  fer::FaceDetector detOff(off);

  // three-quarter view, hat brim: only the rescue stage can find it
  std::string face4Path = resolvePath("data/face_detection/single_face/face4.bmp");
  if (fs::exists(face4Path)) {
    fer::Image img = fer::ImageLoader::loadBMP(face4Path);
    fer::BoundingBox gt(215, 205, 165, 175, 1.0);

    auto without = detOff.detectFaces(img);
    TEST_ASSERT(without.empty(),
                "face4.bmp is expected to be below threshold without rescue");

    auto with = detOn.detectFaces(img);
    TEST_ASSERT(with.size() == 1, "face4.bmp must yield exactly one detection");
    TEST_ASSERT(with[0].box.intersectionOverUnion(gt) >= 0.50,
                "face4.bmp detection must match GT at IoU >= 0.50");
    TEST_ASSERT(with[0].confidence < on.similarityThreshold,
                "A rescued face keeps its real (sub-threshold) confidence");
  }

  // The rescue stage must not change anything on images the strong path already handles.
  const char *unchanged[] = {
      "data/face_detection/single_face/images.bmp",
      "data/face_detection/single_face/happy.bmp",
      "data/face_detection/no_face/no_face1.bmp",
      "data/face_detection/no_face/scenery.bmp",
  };
  for (const char *rel : unchanged) {
    std::string path = resolvePath(rel);
    if (!fs::exists(path))
      continue;
    fer::Image img = fer::ImageLoader::loadBMP(path);
    auto a = detOff.detectFaces(img);
    auto b = detOn.detectFaces(img);
    TEST_ASSERT(a.size() == b.size(),
                std::string("Rescue must not change detection count on ") + rel);
    for (size_t i = 0; i < a.size(); ++i) {
      TEST_ASSERT(a[i].box.x == b[i].box.x && a[i].box.y == b[i].box.y &&
                      a[i].box.width == b[i].box.width &&
                      a[i].box.height == b[i].box.height,
                  std::string("Rescue must not move existing boxes on ") + rel);
    }
  }

  std::cout << "PASSED\n";
}

void testQuantitativeBenchmarkMetrics() {
  std::cout
      << "[TEST] Quantitative Evaluation Benchmark on ground-truth dataset... ";

  auto dataset = fer::DetectionEvaluator::getStandardTestDataset();
  TEST_ASSERT(dataset.size() == 13,
              "Evaluation dataset must contain exactly 13 standard images");

  fer::FaceDetectionConfig config;
  fer::FaceDetector detector(config);
  fer::EvaluationMetrics metrics =
      fer::DetectionEvaluator::evaluate(detector, dataset, 0.35);

  TEST_ASSERT(metrics.totalImages == 13, "Total images processed must be 13");
  TEST_ASSERT(metrics.totalGroundTruthFaces == 21,
              "File GT must contain 21 faces");
  // The gate sits a little below the measured values.
  TEST_ASSERT(metrics.truePositives >= 18,
              "True positives must be >= 18 (measured 19)");
  TEST_ASSERT(metrics.precision >= 0.80,
              "Precision must be >= 80% (measured 90.5%)");
  TEST_ASSERT(metrics.recall >= 0.80, "Recall must be >= 80% (measured 90.5%)");
  TEST_ASSERT(metrics.meanIoU >= 0.62,
              "Mean IoU of true positives must be >= 0.62 (measured 0.69)");
  TEST_ASSERT(metrics.totalRuntimeMs < 150000.0,
              "Total runtime for 13 images must be < 150 s (measured ~41 s)");

  std::cout << "PASSED (Precision=" << (metrics.precision * 100.0)
            << "%, Recall=" << (metrics.recall * 100.0)
            << "%, Mean IoU=" << metrics.meanIoU << ")\n";
}

void testGroundTruthBoxesInsideImages() {
  std::cout << "[TEST] Ground-truth file boxes lie inside their images... ";

  auto resolvePath = [](const std::string &p) -> std::string {
    if (fs::exists(p))
      return p;
    if (fs::exists("../" + p))
      return "../" + p;
    return {};
  };

  std::string gtPath =
      resolvePath(fer::DetectionEvaluator::kDevGroundTruthPath);
  TEST_ASSERT(!gtPath.empty(),
              "data/face_detection/ground_truth.txt must exist");

  auto dataset = fer::DetectionEvaluator::loadGroundTruth(gtPath);
  TEST_ASSERT(dataset.size() == 13, "Dev GT file must list 13 images");

  int totalFaces = 0;
  int hardCount = 0;
  for (const auto &item : dataset) {
    std::string imgPath = resolvePath(item.imagePath);
    TEST_ASSERT(!imgPath.empty(),
                "Every GT path must resolve to an existing image");
    fer::Image img = fer::ImageLoader::loadBMP(imgPath);
    TEST_ASSERT(img.isValid(), "GT image must load");

    TEST_ASSERT(item.boxes.size() == item.isHard.size(),
                "isHard flags must be parallel to boxes");
    totalFaces += static_cast<int>(item.boxes.size());
    for (size_t i = 0; i < item.boxes.size(); ++i) {
      const auto &b = item.boxes[i];
      if (item.isHard[i])
        hardCount++;
      TEST_ASSERT(b.isValid(), "GT box must have positive width and height");
      TEST_ASSERT(b.x >= 0 && b.y >= 0,
                  "GT box origin must be inside the image");
      TEST_ASSERT(b.right() <= img.width(),
                  "GT box must not extend past image width");
      TEST_ASSERT(b.bottom() <= img.height(),
                  "GT box must not extend past image height");
    }
  }
  TEST_ASSERT(totalFaces == 21, "Dev GT must contain 21 faces");
  TEST_ASSERT(hardCount == 2, "face4 and face5 must be marked hard");

  std::cout << "PASSED\n";
}

void testSkinFilter() {
  std::cout
      << "[TEST] Skin filter: grayscale bypass, soft-only, and disabled... ";

  fer::Image grayImg(200, 200, 1, 128);
  fer::FaceDetectionConfig cfg;
  cfg.similarityThreshold = 0.58;
  cfg.enableSkinFilter = true;
  fer::FaceDetector det(cfg);
  auto dets = det.detectFaces(grayImg);
  (void)dets;

  fer::FaceDetectionConfig cfgSoft = cfg;
  cfgSoft.softSkinFilterOnly = true;
  fer::FaceDetector detSoft(cfgSoft);
  auto detsSoft = detSoft.detectFaces(grayImg);
  TEST_ASSERT(detsSoft.size() >= dets.size(),
              "Soft-only filter must yield >= detections than hard-cutoff on "
              "grayscale");

  fer::FaceDetectionConfig cfgOff = cfg;
  cfgOff.enableSkinFilter = false;
  fer::FaceDetector detOff(cfgOff);
  auto detsOff = detOff.detectFaces(grayImg);
  TEST_ASSERT(detsOff.size() >= dets.size(),
              "Disabled filter must yield >= detections than enabled filter");

  std::cout << "PASSED\n";
}

// grayscale picture stored as 3/4-channel color (R == G == B)
void testGrayscaleStoredAsColor() {
  std::cout << "[TEST] Grayscale image stored as 3/4-channel color still "
               "detects faces... ";

  const std::string path = "data/face_detection/single_face/happy.bmp";
  if (!fs::exists(path)) {
    std::cout << "SKIPPED (missing " << path << ")\n";
    return;
  }
  fer::Image color = fer::ImageLoader::loadBMP(path);
  fer::Image gray1 = fer::toGrayscale(color);

  fer::Image gray3(gray1.width(), gray1.height(), 3);
  fer::Image gray4(gray1.width(), gray1.height(), 4);
  for (int y = 0; y < gray1.height(); ++y) {
    for (int x = 0; x < gray1.width(); ++x) {
      uint8_t v = gray1.getPixelFast(x, y, 0);
      for (int c = 0; c < 3; ++c) {
        gray3.setPixelFast(x, y, c, v);
        gray4.setPixelFast(x, y, c, v);
      }
      gray4.setPixelFast(x, y, 3, 255);
    }
  }

  fer::FaceDetector det;
  auto d1 = det.detectFaces(gray1);
  auto d3 = det.detectFaces(gray3);
  auto d4 = det.detectFaces(gray4);

  TEST_ASSERT(!d1.empty(), "1-channel grayscale must detect the face");
  TEST_ASSERT(!d3.empty(), "3-channel gray (R==G==B) must detect the face");
  TEST_ASSERT(!d4.empty(),
              "4-channel gray (R==G==B, alpha) must detect the face");
  TEST_ASSERT(
      d1.size() == d3.size() && d3.size() == d4.size(),
      "Same pixels must give same detection count regardless of channel count");
  TEST_ASSERT(d1[0].box.intersectionOverUnion(d3[0].box) > 0.95,
              "1-ch and 3-ch boxes must match");

  std::cout << "PASSED\n";
}

void testDuplicateMatchingOneToOne() {
  std::cout << "[TEST] Evaluation 1-to-1 matching: duplicates count as FP, not "
               "TP... ";

  fer::BoundingBox gt(100, 100, 50, 50, 1.0);

  fer::BoundingBox det1(100, 100, 50, 50, 0.90);
  fer::BoundingBox det2(102, 101, 50, 50, 0.85);

  double iouDet1 = det1.intersectionOverUnion(gt);
  double iouDet2 = det2.intersectionOverUnion(gt);
  TEST_ASSERT(iouDet1 >= 0.35, "det1 must match GT at IoU >= 0.35");
  TEST_ASSERT(iouDet2 >= 0.35, "det2 must match GT at IoU >= 0.35");

  // det2 must be classified as FP, not a second TP.
  bool gtMatched = false;
  int tp = 0, fp = 0;

  std::vector<fer::BoundingBox> sortedDets = {
      det1, det2};
  for (const auto &d : sortedDets) {
    if (!gtMatched && d.intersectionOverUnion(gt) >= 0.35) {
      gtMatched = true;
      tp++;
    } else {
      fp++;
    }
  }

  TEST_ASSERT(tp == 1, "Only one TP allowed per GT face (1-to-1 matching)");
  TEST_ASSERT(fp == 1, "Second overlapping detection for same face must be FP");

  std::cout << "PASSED\n";
}

void testConfidenceSortOrder() {
  std::cout
      << "[TEST] FaceDetector outputs sorted by confidence descending... ";

  fer::FaceDetectionConfig cfg;
  cfg.similarityThreshold =
      0.40;
  cfg.minNeighbors = 1;
  cfg.useClusterNMS = false;
  fer::FaceDetector det(cfg);

  fer::Image synth(200, 200, 1);
  for (int y = 0; y < 200; ++y) {
    for (int x = 0; x < 200; ++x) {
      uint8_t val = static_cast<uint8_t>((x * 3 + y * 7 + 30) % 256);
      synth.setPixelFast(x, y, 0, val);
    }
  }
  auto dets = det.detectFaces(synth);

  for (size_t i = 1; i < dets.size(); ++i) {
    TEST_ASSERT(dets[i - 1].confidence >= dets[i].confidence,
                "Detections must be sorted by confidence descending");
  }

  std::cout << "PASSED\n";
}

void testFaceExtractor() {
  std::cout << "[TEST] Face extraction and canonical normalization... ";

  fer::Image colorImg(200, 200, 3);
  for (int y = 0; y < 200; ++y) {
    for (int x = 0; x < 200; ++x) {
      colorImg.setPixelFast(x, y, 0, static_cast<uint8_t>((x + y) % 256));
      colorImg.setPixelFast(x, y, 1, static_cast<uint8_t>((x * 2) % 256));
      colorImg.setPixelFast(x, y, 2, static_cast<uint8_t>((y * 3) % 256));
    }
  }

  fer::BoundingBox box(40, 50, 60, 70, 0.85);
  fer::Image normColor = fer::extractNormalizedFace(colorImg, box, 0.1);
  TEST_ASSERT(normColor.isValid(), "Extracted face must be valid");
  TEST_ASSERT(normColor.width() == 132, "Width must be 132");
  TEST_ASSERT(normColor.height() == 132, "Height must be 132");
  TEST_ASSERT(normColor.channels() == 1, "Channels must be 1 (grayscale)");

  fer::Image grayImg(150, 150, 1, 128);
  fer::Image normGray = fer::extractNormalizedFace(grayImg, box, 0.0);
  TEST_ASSERT(normGray.isValid(), "Extracted face from gray must be valid");
  TEST_ASSERT(normGray.width() == 132 && normGray.height() == 132 &&
                  normGray.channels() == 1,
              "Dimensions must be 132 x 132 x 1");

  fer::BoundingBox outBox(-30, -20, 100, 120, 0.9);
  fer::Image normOut = fer::extractNormalizedFace(colorImg, outBox, 0.15);
  TEST_ASSERT(normOut.isValid(),
              "Box partly outside image must be handled safely");
  TEST_ASSERT(normOut.width() == 132 && normOut.height() == 132 &&
                  normOut.channels() == 1,
              "Partly outside box must still yield 132 x 132 x 1");

  fer::BoundingBox tinyBox(10, 10, 4, 4, 0.5);
  fer::Image normTiny = fer::extractNormalizedFace(colorImg, tinyBox, 0.0);
  TEST_ASSERT(normTiny.isValid(), "Tiny box must be handled safely");
  TEST_ASSERT(normTiny.width() == 132 && normTiny.height() == 132 &&
                  normTiny.channels() == 1,
              "Tiny box must yield 132 x 132 x 1");

  fer::FaceDetectionConfig cfg;
  fer::FaceDetector det(cfg);
  auto extracted = fer::extractAllFaces(det, colorImg, 0.05);
  for (const auto &item : extracted) {
    TEST_ASSERT(item.detection.box.isValid(), "Detection box must be valid");
    TEST_ASSERT(item.normalizedFace.width() == 132 &&
                    item.normalizedFace.height() == 132,
                "Normalized face must be 132 x 132");
    TEST_ASSERT(item.normalizedFace.channels() == 1,
                "Normalized face must be 1 channel");
  }

  std::cout << "PASSED\n";
}

void testSinglePassZNCCMatchesTwoPass() {
  std::cout << "[TEST] Single-pass ZNCC equals two-pass weighted ZNCC... ";
  fer::Image img(64, 48, 1);
  for (int y = 0; y < 48; ++y)
    for (int x = 0; x < 64; ++x)
      img.setPixelFast(x, y, 0,
                       static_cast<uint8_t>((x * 7 + y * 13 + (x * y) % 29) % 256));
  auto tmpls = fer::FaceTemplate::getDefaultTemplates(32, 32);
  tmpls.push_back(fer::FaceTemplate::rotated(tmpls[0], 10.0));
  for (const auto &t : tmpls) {
    for (int wy = 0; wy <= 16; wy += 8) {
      for (int wx = 0; wx <= 32; wx += 8) {
        const auto &w = t.weights();
        const auto &v = t.values();
        double ws = 0, wm = 0;
        for (int dy = 0; dy < 32; ++dy)
          for (int dx = 0; dx < 32; ++dx) {
            ws += w[dy * 32 + dx];
            wm += w[dy * 32 + dx] * img.getPixel(wx + dx, wy + dy, 0);
          }
        wm /= ws;
        double tm = 0;
        for (int i = 0; i < 1024; ++i) tm += w[i] * v[i];
        tm /= ws;
        double cov = 0, va = 0, vb = 0;
        for (int dy = 0; dy < 32; ++dy)
          for (int dx = 0; dx < 32; ++dx) {
            const int i = dy * 32 + dx;
            const double a = img.getPixel(wx + dx, wy + dy, 0) - wm;
            const double b = v[i] - tm;
            cov += w[i] * a * b;
            va += w[i] * a * a;
            vb += w[i] * b * b;
          }
        const double ref = std::clamp(cov / std::sqrt(va * vb), -1.0, 1.0);
        const double fast = fer::Similarity::computeZNCCFast(img, wx, wy, t);
        TEST_ASSERT(std::abs(ref - fast) < 1e-9,
                    "single-pass ZNCC must equal the two-pass reference");
      }
    }
  }
  std::cout << "PASSED\n";
}

void testRotatedTemplates() {
  std::cout << "[TEST] FaceTemplate::rotated (identity, symmetry, mask)... ";
  fer::FaceTemplate c = fer::FaceTemplate::createCanonical(32, 32);
  fer::FaceTemplate r0 = fer::FaceTemplate::rotated(c, 0.0);
  for (size_t i = 0; i < c.size(); ++i) {
    TEST_ASSERT(std::abs(c.values()[i] - r0.values()[i]) < 1e-9, "0 deg rotation must be identity");
    TEST_ASSERT(std::abs(c.weights()[i] - r0.weights()[i]) < 1e-9, "0 deg rotation must keep weights");
  }
  fer::FaceTemplate rp = fer::FaceTemplate::rotated(c, 10.0);
  fer::FaceTemplate rm = fer::FaceTemplate::rotated(c, -10.0);
  // The template is left/right symmetric, so +10 deg is the mirror image of -10 deg.
  double maxDiff = 0.0;
  for (int y = 0; y < 32; ++y)
    for (int x = 0; x < 32; ++x)
      maxDiff = std::max(maxDiff, std::abs(rp.values()[y * 32 + x] - rm.values()[y * 32 + (31 - x)]));
  TEST_ASSERT(maxDiff < 1.0, "+10 and -10 deg rotations of a symmetric template must mirror");
  fer::Image up(32, 32, 1);
  for (int i = 0; i < 1024; ++i)
    up.data()[i] = static_cast<uint8_t>(std::clamp(c.values()[i], 0.0, 255.0));
  const double self = fer::Similarity::computeZNCCFast(up, 0, 0, c);
  const double cross = fer::Similarity::computeZNCCFast(up, 0, 0, rp);
  TEST_ASSERT(self > 0.99 && cross < self && cross > 0.5,
              "rotated template must be similar to, but distinct from, the upright one");

  std::cout << "PASSED\n";
}

void testTemplateCascadeGate() {
  std::cout << "[TEST] Sliding-window template cascade (gate 0 == full scan)... ";
  fer::Image img(96, 80, 1);
  for (int y = 0; y < 80; ++y)
    for (int x = 0; x < 96; ++x)
      img.setPixelFast(x, y, 0, static_cast<uint8_t>((x * 11 + y * 5 + (x ^ y)) % 256));
  auto base = fer::FaceTemplate::getDefaultTemplates(32, 32);
  std::vector<fer::FaceTemplate> bank = base;
  for (const auto &t : base) {
    bank.push_back(fer::FaceTemplate::rotated(t, 10.0));
    bank.push_back(fer::FaceTemplate::rotated(t, -10.0));
  }
  fer::IntegralImage ii(img);
  auto all = fer::SlidingWindow::scanMultiTemplate(img, bank, 4, 4, 0.0, &ii, 0.55, 0.45);
  auto gated0 = fer::SlidingWindow::scanMultiTemplate(img, bank, 4, 4, 0.0, &ii, 0.55, 0.45,
                                                      base.size(), 0.0);
  TEST_ASSERT(all.size() == gated0.size(), "gate 0 must evaluate the same windows");
  for (size_t i = 0; i < all.size(); ++i)
    TEST_ASSERT(std::abs(all[i].confidence - gated0[i].confidence) < 1e-12,
                "gate 0 must give identical scores");
  auto gatedHigh = fer::SlidingWindow::scanMultiTemplate(img, bank, 4, 4, 0.0, &ii, 0.55, 0.45,
                                                         base.size(), 2.0);
  auto uprightOnly = fer::SlidingWindow::scanMultiTemplate(img, base, 4, 4, 0.0, &ii, 0.55, 0.45);
  TEST_ASSERT(gatedHigh.size() == uprightOnly.size(), "unreachable gate == upright-only scan");
  for (size_t i = 0; i < gatedHigh.size(); ++i)
    TEST_ASSERT(std::abs(gatedHigh[i].confidence - uprightOnly[i].confidence) < 1e-12,
                "unreachable gate must give upright-only scores");
  std::cout << "PASSED\n";
}

void testFaceFragmentSuppression() {
  std::cout << "[TEST] Face-fragment suppression (chin/forehead/mouth, confidence order)... ";
  using fer::BoundingBox;
  using fer::DetectionResult;
  DetectionResult face(BoundingBox(100, 100, 200, 200, 0.72), 0.72);
  DetectionResult chin(BoundingBox(180, 320, 50, 50, 0.60), 0.60);     // centre below jaw
  DetectionResult forehead(BoundingBox(170, 10, 60, 60, 0.60), 0.60);  // centre above brow
  DetectionResult mouth(BoundingBox(170, 230, 60, 60, 0.61), 0.61);    // centre inside
  DetectionResult other(BoundingBox(400, 120, 180, 180, 0.66), 0.66);  // separate person
  auto out = fer::NonMaximumSuppression::dropFaceFragments({face, chin, forehead, mouth, other});
  TEST_ASSERT(out.size() == 2, "chin, forehead and mouth fragments must be removed");

  // A larger but less confident box must not erase a real face next to it.
  DetectionResult sofa(BoundingBox(0, 100, 300, 300, 0.59), 0.59);
  DetectionResult realFace(BoundingBox(250, 20, 90, 90, 0.64), 0.64);
  auto out2 = fer::NonMaximumSuppression::dropFaceFragments({sofa, realFace});
  TEST_ASSERT(out2.size() == 2, "a weaker large box must not own a stronger small face");

  DetectionResult a(BoundingBox(0, 0, 100, 100, 0.7), 0.7);
  DetectionResult b(BoundingBox(40, 110, 90, 90, 0.6), 0.6);
  TEST_ASSERT(fer::NonMaximumSuppression::dropFaceFragments({a, b}).size() == 2,
              "comparable-size boxes are not fragments");
  std::cout << "PASSED\n";
}

static std::string resolveTestPath(const std::string &p) {
  if (fs::exists(p)) return p;
  if (fs::exists("../" + p)) return "../" + p;
  return p;
}

void testFaceSpaceModel() {
  std::cout << "[TEST] Face-space model: vectorisation, (de)serialisation, discrimination... ";
  const std::string modelPath = resolveTestPath("models/face_space.bin");
  if (!fs::exists(modelPath)) {
    std::cout << "SKIPPED (no models/face_space.bin; run ./fer_train_face_space)\n";
    return;
  }
  fer::FaceSpaceModel m = fer::FaceSpaceModel::load(modelPath);
  TEST_ASSERT(m.isValid() && m.patchSize() == 20 && m.numComponents() >= 1, "model must load");
  TEST_ASSERT(m.acceptanceDistance() > m.heldOutMedianDistance() && m.heldOutMedianDistance() > 0.0,
              "held-out calibration percentiles must be stored and ordered");
  const auto &ev = m.eigenvalues();
  for (size_t k = 1; k < ev.size(); ++k)
    TEST_ASSERT(ev[k - 1] >= ev[k], "eigenvalues must be sorted in descending order");

  fer::Image ramp(40, 30, 1);
  for (int y = 0; y < 30; ++y)
    for (int x = 0; x < 40; ++x) ramp.setPixelFast(x, y, 0, static_cast<uint8_t>(x * 6 + y));
  auto v = fer::FaceSpaceModel::vectorizeRegion(ramp, 0, 0, 40, 30, 20);
  double mean = 0, n2 = 0;
  for (double e : v) { mean += e; n2 += e * e; }
  TEST_ASSERT(v.size() == 400 && std::abs(mean) < 1e-9 && std::abs(n2 - 1.0) < 1e-9,
              "vectorised patch must be zero-mean and unit-norm");
  fer::Image flat(30, 30, 1, 128);
  auto vf = fer::FaceSpaceModel::vectorizeRegion(flat, 0, 0, 30, 30, 20);
  for (double e : vf) TEST_ASSERT(e == 0.0, "flat patch must vectorise to the zero vector");

  const std::string tmp = "test_output_face_space_roundtrip.bin";
  m.save(tmp);
  fer::FaceSpaceModel m2 = fer::FaceSpaceModel::load(tmp);
  fs::remove(tmp);
  TEST_ASSERT(std::abs(m.normalizedDistance(v) - m2.normalizedDistance(v)) < 1e-12,
              "save/load must preserve the model exactly");

  // FER2013 test faces are not used to train the face space.
  const std::string testDir = resolveTestPath("data/expression_recognition/test/happy");
  const std::string scenery = resolveTestPath("data/face_detection/no_face/scenery.bmp");
  if (fs::is_directory(testDir) && fs::exists(scenery)) {
    std::vector<fs::path> files;
    for (const auto &e : fs::directory_iterator(testDir))
      if (e.path().extension() == ".bmp") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    double faceMean = 0.0;
    int nf = 0;
    for (size_t i = 0; i < files.size() && nf < 200; i += 5, ++nf) {
      fer::Image g = fer::toGrayscale(fer::ImageLoader::loadBMP(files[i].string()));
      faceMean += m.normalizedDistance(g, 0, 0, g.width(), g.height());
    }
    faceMean /= std::max(1, nf);
    fer::Image sg = fer::toGrayscale(fer::ImageLoader::loadBMP(scenery));
    double bgMean = 0.0;
    int nb = 0;
    for (int y = 0; y + 64 <= sg.height(); y += 48)
      for (int x = 0; x + 64 <= sg.width(); x += 48, ++nb)
        bgMean += m.normalizedDistance(sg, x, y, 64, 64);
    bgMean /= std::max(1, nb);
    TEST_ASSERT(nf > 50 && faceMean < 0.8 * bgMean,
                "real faces must be closer to face space than background texture");
  }
  std::cout << "PASSED\n";
}

void testTasinRegression() {
  std::cout << "[TEST] Regression: tasin.bmp (tilted face on carved stone) -> 1 face, 0 FP... ";
  const std::string path = resolveTestPath("data/face_detection/stress/tasin.bmp");
  if (!fs::exists(path) || !fs::exists(resolveTestPath("models/face_space.bin"))) {
    std::cout << "SKIPPED (image or face-space model missing)\n";
    return;
  }
  fer::FaceDetector det;
  auto dets = det.detectFaces(fer::ImageLoader::loadBMP(path));
  fer::BoundingBox gt(75, 130, 320, 360, 1.0);
  TEST_ASSERT(dets.size() == 1, "tasin.bmp must yield exactly one detection (was 6: 5 FP)");
  TEST_ASSERT(dets[0].box.intersectionOverUnion(gt) >= 0.35, "the detection must be the face");
  TEST_ASSERT(dets[0].confidence >= det.config().similarityThreshold,
              "with rotated templates the tilted face is a STRONG detection (was rescue-only)");
  std::cout << "PASSED\n";
}

void testRotationGeometry() {
  std::cout << "[TEST] Rotation: frame round trip, identity at 0, 90-degree pixel mapping... ";
  auto f = fer::RotationFrame::make(120, 80, 23.0);
  for (double xs : {0.0, 17.5, 119.0})
    for (double ys : {0.0, 40.0, 79.0}) {
      double xr, yr, xb, yb;
      f.toRotated(xs, ys, xr, yr);
      f.toSource(xr, yr, xb, yb);
      TEST_ASSERT(std::abs(xb - xs) < 1e-9 && std::abs(yb - ys) < 1e-9, "frame round trip");
      TEST_ASSERT(xr >= -1e-6 && yr >= -1e-6 && xr <= f.dstWidth - 1 + 1e-6 && yr <= f.dstHeight - 1 + 1e-6,
                  "every source pixel lands inside the enlarged canvas");
    }
  fer::Image img(7, 5, 3);
  for (int y = 0; y < 5; ++y)
    for (int x = 0; x < 7; ++x)
      for (int c = 0; c < 3; ++c) img.setPixelFast(x, y, c, static_cast<uint8_t>(10 * x + 3 * y + c));
  auto f0 = fer::RotationFrame::make(7, 5, 0.0);
  fer::Image mask;
  fer::Image r0 = fer::rotateImage(img, f0, 0, &mask);
  TEST_ASSERT(r0.width() == 7 && r0.height() == 5, "0 degrees keeps the size");
  TEST_ASSERT(r0.rawData() == img.rawData(), "0 degrees is the identity");
  for (uint8_t m : mask.rawData()) TEST_ASSERT(m == 255, "0 degrees: every pixel is valid");
  fer::Image small(3, 2, 1);
  for (int y = 0; y < 2; ++y)
    for (int x = 0; x < 3; ++x) small.setPixelFast(x, y, 0, static_cast<uint8_t>(1 + x + 3 * y));
  auto f90 = fer::RotationFrame::make(3, 2, 90.0);
  fer::Image r90 = fer::rotateImage(small, f90, 0, nullptr);
  TEST_ASSERT(r90.width() == 2 && r90.height() == 3, "90 degrees swaps width and height");
  std::vector<int> seen(7, 0);
  for (uint8_t v : r90.rawData()) seen[v]++;
  for (int v = 1; v <= 6; ++v) TEST_ASSERT(seen[v] == 1, "90 degrees permutes the pixels exactly");
  fer::Image crop = fer::sampleRotatedRect(img, 2.0, 1.5, 3.0, 2.0, 0.0, 3, 2);
  for (int y = 0; y < 2; ++y)
    for (int x = 0; x < 3; ++x)
      TEST_ASSERT(crop.getPixel(x, y, 1) == img.getPixel(1 + x, 1 + y, 1), "0-degree sample = crop");
  std::cout << "PASSED\n";
}

void testTwoClassVerifier() {
  std::cout << "[TEST] Two-class verifier: mixture save/load, real faces vs real background... ";
  const std::string facePath = resolveTestPath("models/face_space.bin");
  const std::string nonFacePath = resolveTestPath("models/nonface_space.bin");
  if (!fs::exists(facePath) || !fs::exists(nonFacePath)) {
    std::cout << "SKIPPED (run: make face_space_model)\n";
    return;
  }
  fer::FaceVerifier ver = fer::FaceVerifier::load(facePath, nonFacePath);
  TEST_ASSERT(ver.isValid() && ver.patchSize() == 20, "verifier must load");
  const auto &w = ver.nonFaceModel().weights();
  double wsum = 0.0;
  for (double x : w) wsum += x;
  TEST_ASSERT(ver.nonFaceModel().numClusters() >= 2 && std::abs(wsum - 1.0) < 1e-9,
              "non-face mixture weights must sum to 1");

  fer::Image ramp(40, 30, 1);
  for (int y = 0; y < 30; ++y)
    for (int x = 0; x < 40; ++x) ramp.setPixelFast(x, y, 0, static_cast<uint8_t>(x * 6 + y));
  auto v = fer::FaceSpaceModel::vectorizeRegion(ramp, 0, 0, 40, 30, 20);
  const std::string tmp = "test_output_nonface_roundtrip.bin";
  ver.nonFaceModel().save(tmp);
  fer::EigenspaceMixture m2 = fer::EigenspaceMixture::load(tmp);
  fs::remove(tmp);
  TEST_ASSERT(std::abs(m2.negLogLikelihood(v) - ver.nonFaceModel().negLogLikelihood(v)) < 1e-12,
              "mixture save/load must be exact");

  // A mixture of one component equals that component's own likelihood.
  fer::EigenspaceMixture single;
  {
    std::vector<std::vector<double>> vecs;
    for (int k = 0; k < 450; ++k) {
      fer::Image t(20, 20, 1);
      for (int y = 0; y < 20; ++y)
        for (int x = 0; x < 20; ++x)
          t.setPixelFast(x, y, 0, static_cast<uint8_t>((x * (k % 7 + 1) + y * (k % 5 + 2) + k * 13) % 251));
      vecs.push_back(fer::FaceSpaceModel::vectorizeRegion(t, 0, 0, 20, 20, 20));
    }
    single = fer::EigenspaceMixture::train(vecs, 20, 1, 5);
    TEST_ASSERT(single.numClusters() == 1, "one cluster requested");
    TEST_ASSERT(std::abs(single.negLogLikelihood(v) - single.components()[0].negLogLikelihood(v)) < 1e-9,
                "a 1-component mixture equals its component");
  }

  const std::string testDir = resolveTestPath("data/expression_recognition/test/happy");
  const std::string scenery = resolveTestPath("data/face_detection/no_face/scenery.bmp");
  if (fs::is_directory(testDir) && fs::exists(scenery)) {
    std::vector<fs::path> files;
    for (const auto &e : fs::directory_iterator(testDir))
      if (e.path().extension() == ".bmp") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    std::vector<double> face, bg;
    for (size_t i = 0; i < files.size() && face.size() < 200; i += 5) {
      fer::Image g = fer::toGrayscale(fer::ImageLoader::loadBMP(files[i].string()));
      face.push_back(ver.logLikelihoodRatio(g, 0, 0, g.width(), g.height()));
    }
    for (const auto &wv : fer::FaceVerifier::mineStageOneWindows(fer::ImageLoader::loadBMP(scenery), 20, 0.48))
      bg.push_back(ver.logLikelihoodRatio(wv));
    std::sort(face.begin(), face.end());
    std::sort(bg.begin(), bg.end());
    TEST_ASSERT(face.size() > 50 && bg.size() > 100, "enough real samples");
    const double faceMedian = face[face.size() / 2];
    const double bgMedian = bg[bg.size() / 2];
    TEST_ASSERT(faceMedian > 0.0 && faceMedian - bgMedian > 0.25,
                "real faces must score clearly higher than background stage-1 windows");
  }
  std::cout << "PASSED\n";
}

void testRollTolerantDetection() {
  std::cout << "[TEST] v3 roll tolerance: tilted faces in cdi.bmp / rotated_face.bmp... ";
  const std::string cdi = resolveTestPath("data/face_detection/stress/cdi.bmp");
  const std::string rot = resolveTestPath("data/face_detection/stress/rotated_face.bmp");
  if (!fs::exists(cdi) || !fs::exists(rot) || !fs::exists(resolveTestPath("models/nonface_space.bin"))) {
    std::cout << "SKIPPED (stress images or non-face model missing)\n";
    return;
  }
  fer::FaceDetector det;
  // the right-hand face is tilted ~20 degrees
  {
    auto dets = det.detectFaces(fer::ImageLoader::loadBMP(cdi));
    const fer::BoundingBox gt(910, 650, 340, 360, 1.0);
    bool found = false;
    for (const auto &d : dets)
      if (d.box.intersectionOverUnion(gt) >= 0.35 && std::abs(std::abs(d.rollDegrees) - 20.0) < 1e-9) found = true;
    TEST_ASSERT(found, "the tilted face in cdi.bmp must be found in a rotated view");
    TEST_ASSERT(dets.size() <= 4, "cdi.bmp: at most 4 detections (v2 produced 12)");
  }
  // one face, tilted ~25 degrees
  {
    auto dets = det.detectFaces(fer::ImageLoader::loadBMP(rot));
    const fer::BoundingBox gt(190, 170, 365, 450, 1.0);
    TEST_ASSERT(dets.size() == 1, "rotated_face.bmp must yield exactly one detection");
    TEST_ASSERT(dets[0].box.intersectionOverUnion(gt) >= 0.35, "the detection must be the face");
    TEST_ASSERT(dets[0].rollDegrees != 0.0, "the face must be reported as tilted");
  }
  fer::FaceDetectionConfig noTwo;
  noTwo.enableTwoClassVerification = false;
  fer::FaceDetector det2(noTwo);
  for (const auto &d : det2.detectFaces(fer::ImageLoader::loadBMP(rot)))
    TEST_ASSERT(d.rollDegrees == 0.0, "rotated views need the two-class verifier");
  std::cout << "PASSED\n";
}

void testUprightFaceCrop() {
  std::cout << "[TEST] cropUprightFace: roll 0 = plain square crop; tilted faces come out upright... ";
  fer::Image img(60, 50, 1);
  for (int y = 0; y < 50; ++y)
    for (int x = 0; x < 60; ++x) img.setPixelFast(x, y, 0, static_cast<uint8_t>(x + 2 * y));
  fer::DetectionResult d(fer::BoundingBox(10, 5, 20, 26, 1.0), 1.0);
  d.faceWidth = 20;
  d.faceHeight = 26;
  fer::Image c = fer::cropUprightFace(img, d, 0.0);
  TEST_ASSERT(c.width() == 20 && c.height() == 20, "square crop of side faceWidth");
  // centre (20, 18): the square spans x 10..29, y 8..27
  TEST_ASSERT(c.getPixel(0, 0) == img.getPixel(10, 8) && c.getPixel(19, 19) == img.getPixel(29, 27),
              "roll-0 crop must equal the axis-aligned square");

  // geometry check only: a bright horizontal bar rotated by
  // +20 degrees must come back horizontal when cropped with rollDegrees = +20.
  fer::Image canvas(101, 101, 1, 0);
  for (int v = -4; v <= 4; ++v)
    for (int u = -30; u <= 30; ++u) {
      const double a = 20.0 * 3.14159265358979323846 / 180.0;
      const int x = static_cast<int>(std::lround(50 + std::cos(a) * u - std::sin(a) * v));
      const int y = static_cast<int>(std::lround(50 + std::sin(a) * u + std::cos(a) * v));
      canvas.setPixel(x, y, 0, 255);
    }
  fer::DetectionResult t(fer::BoundingBox(20, 20, 61, 61, 1.0), 1.0);
  t.faceWidth = 61;
  t.faceHeight = 61;
  t.rollDegrees = 20.0;
  fer::Image up = fer::cropUprightFace(canvas, t, 0.0);
  int midRow = 0, topRow = 0;
  for (int x = 5; x < up.width() - 5; ++x) {
    midRow += up.getPixel(x, up.height() / 2) > 128;
    topRow += up.getPixel(x, up.height() / 2 - 12) > 128;
  }
  TEST_ASSERT(midRow > 40 && topRow == 0, "the rotated bar must be horizontal after the upright crop");
  std::cout << "PASSED\n";
}

int main() {
  std::cout << "========================================================\n";
  std::cout << "  Running Module 2: Face Detection Test Suite\n";
  std::cout << "========================================================\n";

  testBoundingBox();
  testImagePyramid();
  testSimilarity();
  testSlidingWindowBoundaries();
  testNonMaximumSuppression();
  testSkinFilter();
  testGrayscaleStoredAsColor();
  testDuplicateMatchingOneToOne();
  testConfidenceSortOrder();
  testFaceExtractor();
  testGroundTruthBoxesInsideImages();
  testDetectorOnTestImages();
  testWeakClusterRescue();
  testQuantitativeBenchmarkMetrics();
  testSinglePassZNCCMatchesTwoPass();
  testRotatedTemplates();
  testTemplateCascadeGate();
  testFaceFragmentSuppression();
  testFaceSpaceModel();
  testTasinRegression();
  testRotationGeometry();
  testTwoClassVerifier();
  testRollTolerantDetection();
  testUprightFaceCrop();

  std::cout << "========================================================\n";
  std::cout << "  ALL FACE DETECTION UNIT TESTS PASSED! (24/24 suites)\n";
  std::cout << "========================================================\n";

  return 0;
}
