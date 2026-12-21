#include "FaceDetector.h"
#include "NonMaximumSuppression.h"
#include "Similarity.h"
#include "SlidingWindow.h"
#include "image/Grayscale.h"
#include "image/Resize.h"
#include "image/Rotate.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <set>

namespace fer {

namespace {

struct LocalMinPt {
  int x, y;
  double val;
};

static std::vector<LocalMinPt> findCandidateLocalMinima(const Image &gray,
                                                        int x0, int y0, int x1,
                                                        int y1, int blurR) {
  std::vector<LocalMinPt> minima;
  auto getSmooth = [&](int x, int y) -> double {
    double sum = 0.0;
    int count = 0;
    for (int dy = -blurR; dy <= blurR; ++dy) {
      int py = std::clamp(y + dy, 0, gray.height() - 1);
      for (int dx = -blurR; dx <= blurR; ++dx) {
        int px = std::clamp(x + dx, 0, gray.width() - 1);
        sum += gray.getPixel(px, py, 0);
        count++;
      }
    }
    return sum / count;
  };

  int margin = std::max(2, blurR);
  for (int y = y0 + margin; y < y1 - margin; ++y) {
    for (int x = x0 + margin; x < x1 - margin; ++x) {
      double c = getSmooth(x, y);
      bool isMin = true;
      double sumSurr = 0.0;
      int countSurr = 0;
      for (int dy = -margin; dy <= margin; ++dy) {
        for (int dx = -margin; dx <= margin; ++dx) {
          if (dx == 0 && dy == 0)
            continue;
          double v = getSmooth(x + dx, y + dy);
          if (v < c) {
            isMin = false;
            break;
          }
          if (std::max(std::abs(dx), std::abs(dy)) == margin) {
            sumSurr += v;
            countSurr++;
          }
        }
        if (!isMin)
          break;
      }
      if (isMin && countSurr > 0) {
        double contrast = (sumSurr / countSurr) - c;
        if (contrast >= 1.0) {
          minima.push_back({x, y, c});
        }
      }
    }
  }
  return minima;
}

bool isSkinPixel(uint8_t r, uint8_t g, uint8_t b) noexcept {
  double sum = static_cast<double>(r) + g + b;
  if (sum < 40.0) {
    return false; // Exclude deep shadows/black
  }
  // Red prominence invariant across human complexions
  if (r <= g || (r - g < 6) || (r - b < 6)) {
    return false;
  }
  double minVal = std::min({r, g, b});
  double sat = 1.0 - (3.0 * minVal) / sum;
  if (sat < 0.10) {
    return false; // Exclude washed-out whites/grays
  }

  double y = 0.299000 * r + 0.587000 * g + 0.114000 * b;
  if (y < 30.0)
    return false;
  double cb = -0.168736 * r - 0.331264 * g + 0.500000 * b + 128.0;
  double cr = 0.500000 * r - 0.418688 * g - 0.081312 * b + 128.0;
  return (cb >= 75.0 && cb <= 135.0 && cr >= 130.0 && cr <= 175.0 &&
          (cr - cb) >= 10.0);
}

double computeSkinRatio(const Image &colorImg,
                        const BoundingBox &box) noexcept {
  if (colorImg.channels() < 3) {
    return 1.0;
  }
  int imgW = colorImg.width();
  int imgH = colorImg.height();

  int skinCount = 0;
  int totalSampled = 0;

  for (int dy = 0; dy < box.height; dy += 2) {
    int py = box.y + dy;
    if (py < 0 || py >= imgH)
      continue;
    for (int dx = 0; dx < box.width; dx += 2) {
      int px = box.x + dx;
      if (px < 0 || px >= imgW)
        continue;

      uint8_t r = colorImg.getPixelFast(px, py, 0);
      uint8_t g = colorImg.getPixelFast(px, py, 1);
      uint8_t b = colorImg.getPixelFast(px, py, 2);

      if (isSkinPixel(r, g, b)) {
        skinCount++;
      }
      totalSampled++;
    }
  }

  if (totalSampled == 0)
    return 0.0;
  return static_cast<double>(skinCount) / totalSampled;
}

// A 3/4-channel image whose R, G and B are (nearly) identical everywhere is a
// grayscale picture that was merely *stored* as color (very common for BMP
// exports). It carries no chrominance, so the skin filter must not be applied
// to it.
bool isEffectivelyGrayscale(const Image &img) noexcept {
  if (img.channels() < 3)
    return true;
  const int w = img.width();
  const int h = img.height();
  const int step = 3; // sample every 3rd pixel in both directions
  long total = 0, colored = 0;
  for (int y = 0; y < h; y += step) {
    for (int x = 0; x < w; x += step) {
      int r = img.getPixelFast(x, y, 0);
      int g = img.getPixelFast(x, y, 1);
      int b = img.getPixelFast(x, y, 2);
      int spread = std::max({r, g, b}) - std::min({r, g, b});
      ++total;
      if (spread > 6)
        ++colored; // tolerate tiny JPEG/BMP conversion noise
    }
  }
  return total == 0 || (static_cast<double>(colored) / total) < 0.02;
}

} // anonymous namespace

FaceDetector::FaceDetector(const FaceDetectionConfig &config)
    : config_(config) {
  resetTemplates();
}

void FaceDetector::ensureFaceSpaceModel() {
  if (faceSpaceLoadAttempted_ || !config_.enableFaceSpaceVerification) {
    return;
  }
  faceSpaceLoadAttempted_ = true;
  // Resolve relative to the working directory, then one level up (tests are often run
  // from a build/ sub-directory).
  std::string path = config_.faceSpaceModelPath;
  if (!std::filesystem::exists(path) &&
      std::filesystem::exists("../" + config_.faceSpaceModelPath)) {
    path = "../" + config_.faceSpaceModelPath;
  }
  try {
    faceSpace_ = FaceSpaceModel::load(path);
  } catch (const std::exception &ex) {
    faceSpace_ = FaceSpaceModel();
    std::cerr << "[FaceDetector WARNING] Face-space verification DISABLED: " << ex.what()
              << "\n    Train it with: ./fer_train_face_space   (expected at "
              << config_.faceSpaceModelPath << ")\n";
    return;
  }
  if (config_.enableTwoClassVerification) {
    std::string nfPath = config_.nonFaceModelPath;
    if (!std::filesystem::exists(nfPath) &&
        std::filesystem::exists("../" + config_.nonFaceModelPath)) {
      nfPath = "../" + config_.nonFaceModelPath;
    }
    try {
      verifier_ = FaceVerifier(faceSpace_, EigenspaceMixture::load(nfPath));
      if (!verifier_.isValid()) {
        throw std::runtime_error("face / non-face patch sizes differ");
      }
    } catch (const std::exception &ex) {
      verifier_ = FaceVerifier();
      std::cerr << "[FaceDetector WARNING] Two-class verification DISABLED (falling back to the "
                   "one-class face-space test): "
                << ex.what() << "\n    Train it with: make face_space_model   (expected at "
                << config_.nonFaceModelPath << ")\n";
    }
  }
}

bool FaceDetector::faceSpaceActive() {
  ensureFaceSpaceModel();
  return config_.enableFaceSpaceVerification && faceSpace_.isValid();
}

bool FaceDetector::twoClassActive() {
  ensureFaceSpaceModel();
  return config_.enableFaceSpaceVerification && config_.enableTwoClassVerification &&
         verifier_.isValid();
}

double FaceDetector::faceSpaceMultiplier(double d) const noexcept {
  const double good = config_.faceSpaceGoodDistance;
  const double bad = std::max(good + 1e-9, config_.faceSpaceMaxDistance);
  if (d <= good) return 1.0;
  if (d >= bad) return 0.0;
  return 1.0 - (d - good) / (bad - good);
}

void FaceDetector::resetTemplates() {
  templates_ = FaceTemplate::getDefaultTemplates(config_.windowWidth,
                                                 config_.windowHeight);
  numUprightTemplates_ = templates_.size();
  // Head-roll tolerance: add +/- rotated copies of every upright default template.
  if (config_.templateRotationDegrees > 0.0) {
    const size_t upright = templates_.size();
    for (size_t i = 0; i < upright; ++i) {
      templates_.push_back(
          FaceTemplate::rotated(templates_[i], config_.templateRotationDegrees));
      templates_.push_back(
          FaceTemplate::rotated(templates_[i], -config_.templateRotationDegrees));
    }
  }
}

std::vector<DetectionResult> FaceDetector::detectUpright(const Image &image, const Image &gray,
                                                         bool useSkinFilter,
                                                         const IntegralImage *validMask,
                                                         int minFace, int maxFace) {
  std::vector<DetectionResult> results;
  if (!gray.isValid()) {
    return results;
  }

  // Ensure templates are populated
  if (templates_.empty()) {
    resetTemplates();
  }

  // Step 2: Construct multi-scale Image Pyramid
  // Rotated views (validMask != nullptr) are a fallback for tilted faces and may use a coarser
  // pyramid to save time.
  const double pyramidFactor =
      (validMask != nullptr) ? config_.rotatedPyramidScaleFactor : config_.pyramidScaleFactor;
  ImagePyramid pyramid =
      ImagePyramid::create(gray, pyramidFactor, config_.windowWidth, config_.windowHeight);

  if (pyramid.empty()) {
    return results;
  }

  const bool useFaceSpace = faceSpaceActive();

  // Step 3: Multi-scale Sliding Window scanning across pyramid levels.
  // Windows are scanned down to a slightly lower "weak" threshold so that the
  // weak-cluster rescue stage (Step 5b) can see faces whose peak score is just
  // under similarityThreshold. The strong path below only ever receives
  // candidates that reach similarityThreshold, exactly as before.
  const double weakThreshold =
      config_.enableWeakClusterRescue
          ? std::max(0.0, config_.similarityThreshold - config_.weakCandidateMargin)
          : config_.similarityThreshold;

  std::vector<DetectionResult> rawCandidates; // strong path (>= similarityThreshold)
  std::vector<DetectionResult> weakPool;      // weak + strong evidence for the rescue stage

  for (const auto &level : pyramid.levels()) {
    // Precompute integral image for O(1) rectangular statistics at this scale
    IntegralImage ii(level.image);

    // Run sliding-window on current pyramid level
    std::vector<BoundingBox> levelBoxes = SlidingWindow::scanMultiTemplate(
        level.image, templates_, config_.strideX, config_.strideY,
        weakThreshold, &ii, config_.znccWeight, config_.structureWeight,
        numUprightTemplates_, config_.rotatedTemplateGate);

    // Map candidate bounding boxes back to original image space
    for (auto box : levelBoxes) {
      BoundingBox origBox = level.mapToOriginal(box);

      // Filter by configured minimum and maximum face dimensions
      if (origBox.width < minFace || origBox.height < minFace ||
          origBox.width > maxFace || origBox.height > maxFace) {
        continue;
      }

      // Rotated views: ignore windows that reach into the empty corners of the canvas.
      if (validMask != nullptr &&
          validMask->getRectMean(origBox.x, origBox.y, origBox.right(), origBox.bottom()) <
              255.0 * config_.rotatedValidFraction) {
        continue;
      }

      // Only windows that reached the real threshold may enter the strong path
      const bool strongEligible = box.confidence >= config_.similarityThreshold;

      // In color images, evaluate skin chromaticity if enabled
      if (useSkinFilter) {
        double skinRatio = computeSkinRatio(image, origBox);
        // If not soft-only mode, enforce minimal threshold
        if (!config_.softSkinFilterOnly &&
            skinRatio < config_.skinHardRejectRatio) {
          continue; // Discard non-skin surfaces in color images
        }
        if (skinRatio < config_.skinRatioThreshold) {
          double factor =
              0.60 + 0.40 * std::clamp(skinRatio / config_.skinRatioThreshold,
                                       0.0, 1.0);
          box.confidence *= factor;
          origBox.confidence = box.confidence;
        }
      }

      // Stage 2 (face-space verification): rescore the window by how face-like it is under
      // the eigenface model learned from real FER2013 faces. Evaluated on the pyramid-level
      // window itself (already anti-aliased by the pyramid), only for the few windows that
      // survived stage 1, so its O(K*D) cost is negligible.
      if (useFaceSpace) {
        box.confidence *= faceSpaceMultiplier(
            faceSpace_.normalizedDistance(level.image, box.x, box.y, box.width, box.height));
        origBox.confidence = box.confidence;
      }

      if (strongEligible && box.confidence >= config_.similarityThreshold) {
        rawCandidates.emplace_back(origBox, box.confidence, level.levelIndex,
                                   level.nominalScale);
      }
      if (config_.enableWeakClusterRescue && box.confidence >= weakThreshold) {
        weakPool.emplace_back(origBox, box.confidence, level.levelIndex,
                              level.nominalScale);
      }
    }
  }

  // Step 4: Non-Maximum Suppression (NMS) to eliminate redundant overlapping
  // boxes
  if (config_.useClusterNMS && config_.minNeighbors >= 2) {
    results = NonMaximumSuppression::clusterSuppress(
        rawCandidates, config_.nmsThreshold, config_.minNeighbors);
  } else {
    results =
        NonMaximumSuppression::suppress(rawCandidates, config_.nmsThreshold);
  }

  if (config_.nestedContainmentThreshold > 0.0) {
    results = NonMaximumSuppression::dropNested(
        results, config_.nestedContainmentThreshold);
  }
  if (config_.enableCenterNestedSuppression) {
    results = NonMaximumSuppression::dropCenterNested(
        results, config_.centerNestedAreaRatio);
  }

  // Step 5: Post-NMS Verification (Option 4b Eye-Pair & Option 4c Mirror
  // Symmetry)
  if (config_.enableEyePairVerification || config_.enableMirrorSymmetry) {
    std::vector<DetectionResult> verified;
    verified.reserve(results.size());
    for (auto &det : results) {
      if (config_.enableEyePairVerification) {
        double eyeM = verifyEyePair(gray, det.box);
        det.confidence *= eyeM;
        det.box.confidence = det.confidence;
      }
      if (config_.enableMirrorSymmetry) {
        det.confidence *= mirrorSymmetryMultiplier(gray, det.box);
        det.box.confidence = det.confidence;
      }
      if (det.confidence >= config_.similarityThreshold) {
        verified.push_back(det);
      }
    }
    results = std::move(verified);
  }

  // Step 5b: Weak-cluster rescue (additive: adds faces, never moves the detections above).
  if (config_.enableWeakClusterRescue && !weakPool.empty()) {
    rescueWeakFaces(gray, std::move(weakPool), results,
                    static_cast<int>(pyramid.levels().size()));
    // Rescued boxes in a rotated view must also lie inside the real photo.
    if (validMask != nullptr) {
      std::vector<DetectionResult> inside;
      for (auto &r : results) {
        if (validMask->getRectMean(r.box.x, r.box.y, r.box.right(), r.box.bottom()) >=
            255.0 * config_.rotatedValidFraction) {
          inside.push_back(r);
        }
      }
      results = std::move(inside);
    }
  }

  // Step 6: remove face fragments (sub-part responses of an accepted face). Runs after
  // the rescue stage so rescued faces can own fragments too.
  if (config_.enableFragmentSuppression) {
    results = NonMaximumSuppression::dropFaceFragments(
        std::move(results), config_.fragmentMaxAreaRatio, config_.fragmentVerticalMargin);
  }

  // Sort final detections by confidence descending with deterministic
  // coordinate tie-breaking
  std::sort(results.begin(), results.end(),
            [](const DetectionResult &a, const DetectionResult &b) {
              if (std::abs(a.confidence - b.confidence) > 1e-7) {
                return a.confidence > b.confidence;
              }
              if (a.box.x != b.box.x)
                return a.box.x < b.box.x;
              if (a.box.y != b.box.y)
                return a.box.y < b.box.y;
              if (a.box.width != b.box.width)
                return a.box.width < b.box.width;
              return a.box.height < b.box.height;
            });

  return results;
}

namespace {

// One scanned view of the photo: the upright working image, or a rotated copy of it.
struct View {
  RotationFrame frame;   // working image -> this view
  Image color;           // for the skin filter (empty when the filter is off)
  Image gray;
  IntegralImage mask;    // valid-pixel mask (rotated views only)
  bool rotated{false};
};

// A detection found in one view, remembered in that view's coordinates for refinement.
struct ViewCandidate {
  DetectionResult det;   // in WORKING-image coordinates (axis-aligned box + roll)
  BoundingBox viewBox;   // in the view's coordinates (upright face box)
  size_t viewIndex{0};
};

// Maps an upright face box of a view back to the working image: axis-aligned box of the
// rotated face rectangle, plus the roll angle and the face's own size.
DetectionResult toWorking(const View &v, const BoundingBox &vb, double conf,
                          const FaceDetectionConfig &cfg) {
  // Output box convention (see FaceDetectionConfig::outputBoxWidthScale): the face rectangle
  // is derived from the square stage-1 window in the view where the face is upright.
  const double side = vb.width;
  const double fw = cfg.outputBoxWidthScale * side;
  const double fh = cfg.outputBoxHeightScale * side;
  const double cxr = vb.x + 0.5 * vb.width;
  const double cyr = vb.y + 0.5 * vb.height - cfg.outputBoxShiftUp * side;
  double cx, cy;
  v.frame.toSource(cxr, cyr, cx, cy);
  const double ac = std::abs(v.frame.cosT), as = std::abs(v.frame.sinT);
  const double bw = ac * fw + as * fh;
  const double bh = as * fw + ac * fh;
  BoundingBox b(static_cast<int>(std::lround(cx - 0.5 * bw)), static_cast<int>(std::lround(cy - 0.5 * bh)),
                static_cast<int>(std::lround(bw)), static_cast<int>(std::lround(bh)), conf);
  DetectionResult d(b, conf);
  d.rollDegrees = v.frame.degrees;
  d.faceWidth = static_cast<int>(std::lround(fw));
  d.faceHeight = static_cast<int>(std::lround(fh));
  d.centerX = cx;   // v4: unclamped face centre (working-image pixels)
  d.centerY = cy;
  return d;
}

// Greedy cross-view suppression: the same face is usually found in two neighbouring views
// (templates overlap by +/-10 degrees). Keep the most confident; drop any other whose box
// overlaps it (IoU) or whose centre lies inside it.
std::vector<ViewCandidate> mergeViews(std::vector<ViewCandidate> c, double iou, bool byVerifier) {
  std::stable_sort(c.begin(), c.end(), [byVerifier](const ViewCandidate &a, const ViewCandidate &b) {
    return byVerifier ? a.det.verifierScore > b.det.verifierScore : a.det.confidence > b.det.confidence;
  });
  std::vector<ViewCandidate> kept;
  for (const auto &cand : c) {
    const int cx = cand.det.box.x + cand.det.box.width / 2;
    const int cy = cand.det.box.y + cand.det.box.height / 2;
    bool dup = false;
    for (const auto &k : kept) {
      const int kx = k.det.box.x + k.det.box.width / 2;
      const int ky = k.det.box.y + k.det.box.height / 2;
      if (cand.det.box.intersectionOverUnion(k.det.box) > iou || k.det.box.contains(cx, cy) ||
          cand.det.box.contains(kx, ky)) {
        dup = true;
        break;
      }
    }
    if (!dup) kept.push_back(cand);
  }
  return kept;
}

} // namespace

std::vector<DetectionResult> FaceDetector::detectFaces(const Image &image) {
  std::vector<DetectionResult> results;
  if (!image.isValid()) {
    return results;
  }

  // Step 0: working resolution. Big photos are scanned smaller (the pyramid would otherwise
  // spend most of its time on levels whose windows are far smaller than any face we accept).
  double f = 1.0;
  Image work;
  const int longSide = std::max(image.width(), image.height());
  if (config_.maxWorkingDimension > 0 && longSide > config_.maxWorkingDimension) {
    f = static_cast<double>(config_.maxWorkingDimension) / longSide;
    work = resize(image, std::max(1, static_cast<int>(std::lround(image.width() * f))),
                  std::max(1, static_cast<int>(std::lround(image.height() * f))));
  } else {
    work = image;
  }

  // Step 1: grayscale. Skin chrominance only makes sense for genuinely coloured images. A
  // grayscale image stored as 24/32-bit (R==G==B) has no chroma, so every window would be
  // rejected.
  Image workGray = (work.channels() == 1) ? work : toGrayscale(work);
  const bool useSkinFilter =
      config_.enableSkinFilter && work.channels() >= 3 && !isEffectivelyGrayscale(work);
  const int minFace = std::max(1, static_cast<int>(std::floor(config_.minimumFaceSize * f)));
  const int maxFace = std::max(minFace, static_cast<int>(std::ceil(config_.maximumFaceSize * f)));

  // Step 2: scan every view (upright + rotated copies) with the upright pipeline.
  // Rotated views are only safe with the two-class verifier (they add extra hypotheses, and
  // stage 1 alone cannot tell which of them are faces), so without it only 0 degrees is used.
  const bool twoClass = twoClassActive();
  std::vector<double> angles;
  angles.push_back(0.0);
  if (twoClass) {
    for (double a : config_.rollAngles) {
      if (std::abs(a) > 1e-9) angles.push_back(a);
    }
  }
  std::vector<View> views;
  views.reserve(angles.size());
  std::vector<ViewCandidate> upright, rotated;
  for (double a : angles) {
    View v;
    v.frame = RotationFrame::make(workGray.width(), workGray.height(), a);
    v.rotated = std::abs(a) > 1e-9;
    if (!v.rotated) {
      v.gray = workGray;
      if (useSkinFilter) v.color = work;
    } else {
      Image mask;
      v.gray = rotateImage(workGray, v.frame, 128, &mask);
      v.mask = IntegralImage(mask);
      if (useSkinFilter) v.color = rotateImage(work, v.frame, 0);
    }
    const auto dets = detectUpright(useSkinFilter ? v.color : v.gray, v.gray, useSkinFilter,
                                    v.rotated ? &v.mask : nullptr, minFace, maxFace);
    views.push_back(std::move(v));
    for (const auto &d : dets) {
      ViewCandidate c;
      c.det = toWorking(views.back(), d.box, d.confidence, config_);
      c.det.pyramidLevel = d.pyramidLevel;
      c.det.scale = d.scale;
      c.viewBox = d.box;
      c.viewIndex = views.size() - 1;
      (views.back().rotated ? rotated : upright).push_back(c);
    }
  }

  // Step 3 (v3): two-class eigenspace verification, done in the view in which the face is
  // upright. Accept / reject uses the LLR of the box that stage 1 produced. (Measured: taking
  // the maximum LLR over a local search first lets background climb to face-like scores —
  // detection-level AUC 0.89 before the search vs 0.71 after — so boxes are not re-centred.)
  auto verify = [&](std::vector<ViewCandidate> &cands, double threshold) {
    std::vector<ViewCandidate> kept;
    for (auto &c : cands) {
      const View &v = views[c.viewIndex];
      const double llr =
          verifier_.logLikelihoodRatio(v.gray, c.viewBox.x, c.viewBox.y, c.viewBox.width, c.viewBox.height);
      if (llr < threshold) {
        continue;
      }
      c.det.verifierScore = llr;
      kept.push_back(c);
    }
    cands = std::move(kept);
  };

  if (twoClass) {
    verify(upright, config_.llrAcceptThreshold);
    verify(rotated, config_.llrAcceptThresholdRotated);

    // Step 4: rotated views are a FALLBACK for tilted faces. A rotated-view detection is kept
    // only where the upright view found nothing: it may not overlap an upright detection, and
    // its centre may not fall inside one (expanded by 35%, the same margin the weak-cluster
    // rescue uses) — otherwise it is a second look at an already-found face or one of its parts.
    std::vector<ViewCandidate> extra;
    for (auto &r : rotated) {
      const int rx = r.det.box.x + r.det.box.width / 2;
      const int ry = r.det.box.y + r.det.box.height / 2;
      bool clash = false;
      for (auto &u : upright) {
        const BoundingBox &ub = u.det.box;
        const int mx = static_cast<int>(std::lround(0.35 * ub.width));
        const int my = static_cast<int>(std::lround(0.35 * ub.height));
        const int ux = ub.x + ub.width / 2;
        const int uy = ub.y + ub.height / 2;
        if (r.det.box.intersectionOverUnion(ub) > 0.10 || r.det.box.contains(ux, uy) ||
            (rx >= ub.x - mx && rx < ub.right() + mx && ry >= ub.y - my && ry < ub.bottom() + my)) {
          clash = true;
          // Same face, but clearly better explained as TILTED (the rotated view, where it is
          // upright, gives a much higher face/non-face ratio): keep the rotated version, so the
          // roll angle is known and the expression crop can be made upright.
          if (r.det.box.intersectionOverUnion(ub) > 0.30 &&
              r.det.verifierScore >= u.det.verifierScore + config_.rollPreferenceMargin) {
            u = r;
          }
          break;
        }
      }
      if (!clash) extra.push_back(r);
    }
    // The same tilted face is often found in both rotated views: keep the better-verified one.
    extra = mergeViews(std::move(extra), config_.nmsThreshold, true);
    upright.insert(upright.end(), extra.begin(), extra.end());
  }

  results.reserve(upright.size());
  for (auto &c : upright) results.push_back(c.det);

  // Fragment suppression once more on the final face-shaped boxes (a neck or chin response
  // below a face now falls inside that face's zone).
  if (config_.enableFragmentSuppression) {
    results = NonMaximumSuppression::dropFaceFragments(
        std::move(results), config_.fragmentMaxAreaRatio, config_.fragmentVerticalMargin);
  }

  // Step 6: back to original-image coordinates.
  for (auto &d : results) {
    if (f != 1.0) {
      const double cx = (d.box.x + 0.5 * d.box.width) / f;
      const double cy = (d.box.y + 0.5 * d.box.height) / f;
      const double w = d.box.width / f, h = d.box.height / f;
      d.box = BoundingBox(static_cast<int>(std::lround(cx - 0.5 * w)), static_cast<int>(std::lround(cy - 0.5 * h)),
                          static_cast<int>(std::lround(w)), static_cast<int>(std::lround(h)), d.confidence);
      d.faceWidth = static_cast<int>(std::lround(d.faceWidth / f));
      d.faceHeight = static_cast<int>(std::lround(d.faceHeight / f));
      if (d.centerX >= 0.0) { d.centerX /= f; d.centerY /= f; }
    }
    d.box.clampToImage(image.width(), image.height());
    d.box.confidence = d.confidence;
  }

  std::sort(results.begin(), results.end(),
            [](const DetectionResult &a, const DetectionResult &b) {
              if (std::abs(a.confidence - b.confidence) > 1e-7) {
                return a.confidence > b.confidence;
              }
              if (a.box.x != b.box.x) return a.box.x < b.box.x;
              if (a.box.y != b.box.y) return a.box.y < b.box.y;
              if (a.box.width != b.box.width) return a.box.width < b.box.width;
              return a.box.height < b.box.height;
            });
  return results;
}

double FaceDetector::verifyEyePair(const Image &gray,
                                   const BoundingBox &box) const {
  int x0 = std::max(0, box.x);
  int y0 = std::max(0, box.y);
  int x1 = std::min(gray.width(), box.x + box.width);
  int y1 = std::min(gray.height(), box.y + box.height);
  int w = x1 - x0;
  int h = y1 - y0;

  if (w < 16 || h < 16)
    return 1.0;

  int blurR = std::clamp(w / 32, 1, 3);
  int eyeY0 = y0 + static_cast<int>(0.15 * h);
  int eyeY1 = y0 + static_cast<int>(0.55 * h);

  int leftX0 = x0 + static_cast<int>(0.12 * w);
  int leftX1 = x0 + static_cast<int>(0.48 * w);
  auto leftMin =
      findCandidateLocalMinima(gray, leftX0, eyeY0, leftX1, eyeY1, blurR);

  int rightX0 = x0 + static_cast<int>(0.52 * w);
  int rightX1 = x0 + static_cast<int>(0.88 * w);
  auto rightMin =
      findCandidateLocalMinima(gray, rightX0, eyeY0, rightX1, eyeY1, blurR);

  if (leftMin.empty() || rightMin.empty()) {
    return config_.eyePenaltyNoMin;
  }

  double sumUpper = 0.0;
  int countUpper = 0;
  for (int y = eyeY0; y < eyeY1; ++y) {
    for (int x = leftX0; x < rightX1; ++x) {
      sumUpper += gray.getPixel(x, y, 0);
      countUpper++;
    }
  }
  double meanUpper = (countUpper > 0) ? (sumUpper / countUpper) : 128.0;

  double bestScore = 0.0;
  for (const auto &lm : leftMin) {
    for (const auto &rm : rightMin) {
      double dx = static_cast<double>(rm.x - lm.x) / w;
      double dy = std::abs(static_cast<double>(lm.y - rm.y)) / h;
      double midX = x0 + 0.5 * w;
      double symX = std::abs((midX - lm.x) - (rm.x - midX)) / w;

      if (dx < 0.28 || dx > 0.60)
        continue;
      if (dy > 0.15)
        continue;
      if (symX > 0.12)
        continue;

      double lDepth = meanUpper - lm.val;
      double rDepth = meanUpper - rm.val;
      if (lDepth < 3.0 || rDepth < 3.0)
        continue;

      double minD = std::min(lDepth, rDepth);
      double depthFactor = std::clamp(minD / config_.eyeMinDepth, 0.0, 1.0);
      double geomFactor = (1.0 - dy / 0.15) * (1.0 - symX / 0.12);
      double score = 0.6 * depthFactor + 0.4 * geomFactor;
      if (score > bestScore)
        bestScore = score;
    }
  }

  if (bestScore == 0.0)
    return config_.eyePenaltyNoMin;
  if (bestScore >= 0.70)
    return 1.0;
  double t = bestScore / 0.70;
  return config_.eyePenaltyNoMin + (1.0 - config_.eyePenaltyNoMin) * t;
}

double FaceDetector::mirrorSymmetryMultiplier(const Image &gray,
                                               const BoundingBox &box) const {
  double sym = Similarity::computeMirrorSymmetry(gray, box);
  if (sym >= config_.mirrorSymmetryThreshold) {
    return 1.0;
  }
  return config_.mirrorSymmetryBasePenalty +
         (1.0 - config_.mirrorSymmetryBasePenalty) *
             std::clamp(sym / config_.mirrorSymmetryThreshold, 0.0, 1.0);
}

void FaceDetector::rescueWeakFaces(const Image &gray,
                                   std::vector<DetectionResult> weakPool,
                                   std::vector<DetectionResult> &accepted,
                                   int totalPyramidLevels) const {
  if (weakPool.empty()) {
    return;
  }

  // Group the pool into IoU-connected clusters (same grouping rule as
  // NonMaximumSuppression::clusterSuppress), remembering which pyramid levels
  // each cluster spans.
  std::sort(weakPool.begin(), weakPool.end(),
            [](const DetectionResult &a, const DetectionResult &b) {
              return a.confidence > b.confidence;
            });

  struct Cluster {
    std::vector<DetectionResult> members;
    std::set<int> levels;
  };
  std::vector<Cluster> clusters;
  for (const auto &cand : weakPool) {
    Cluster *target = nullptr;
    for (auto &cl : clusters) {
      for (const auto &m : cl.members) {
        if (cand.box.intersectionOverUnion(m.box) > config_.nmsThreshold) {
          target = &cl;
          break;
        }
      }
      if (target != nullptr) {
        break;
      }
    }
    if (target == nullptr) {
      clusters.emplace_back();
      target = &clusters.back();
    }
    target->members.push_back(cand);
    target->levels.insert(cand.pyramidLevel);
  }

  // Strongest peak first, so the most convincing weak cluster claims its area.
  std::sort(clusters.begin(), clusters.end(),
            [](const Cluster &a, const Cluster &b) {
              return a.members.front().confidence > b.members.front().confidence;
            });

  for (const auto &cl : clusters) {
    const double peak = cl.members.front().confidence;

    // Strong clusters belong to the main path (and were already judged there).
    if (peak >= config_.similarityThreshold) {
      continue;
    }

    // Multi-scale persistence: many windows over many pyramid levels.
    //
    // config_.weakMinLevels/weakMinMembers are tuned for faces near the window's
    // native scale, where dozens of pyramid levels remain to accumulate evidence
    // in. A face that fills most of the frame is only ever matched near the
    // *tail* of the pyramid (the downsampled image shrinks below windowWidth x
    // windowHeight and the pyramid terminates soon after), so only a handful of
    // levels geometrically exist for it to persist across. Requiring the same
    // fixed absolute counts there silently discards every genuine large/close-up
    // face. Scale the requirement down by how many levels are actually left from
    // where the cluster starts.
    const int minLevelInCluster = *cl.levels.begin();
    const int levelsAvailable =
        std::max(1, totalPyramidLevels - minLevelInCluster);
    const int effectiveMinLevels = std::min(
        config_.weakMinLevels,
        std::max(3, static_cast<int>(std::ceil(0.5 * levelsAvailable))));
    const int effectiveMinMembers = std::min(
        config_.weakMinMembers, std::max(3, effectiveMinLevels * 2));

    if (static_cast<int>(cl.members.size()) < effectiveMinMembers ||
        static_cast<int>(cl.levels.size()) < effectiveMinLevels) {
      continue;
    }

    // Confidence-weighted fusion of the member boxes.
    double totalW = 0.0, fx = 0.0, fy = 0.0, fw = 0.0, fh = 0.0;
    for (const auto &m : cl.members) {
      const double w = std::max(0.01, m.confidence);
      totalW += w;
      fx += m.box.x * w;
      fy += m.box.y * w;
      fw += m.box.width * w;
      fh += m.box.height * w;
    }
    BoundingBox fused(static_cast<int>(std::round(fx / totalW)),
                      static_cast<int>(std::round(fy / totalW)),
                      static_cast<int>(std::round(fw / totalW)),
                      static_cast<int>(std::round(fh / totalW)), peak);
    if (fused.width < config_.minimumFaceSize ||
        fused.height < config_.minimumFaceSize) {
      continue;
    }

    // A weak face must show a complete anthropometric eye pair (full score).
    const double eyeM = verifyEyePair(gray, fused);
    if (eyeM < 1.0 - 1e-9) {
      continue;
    }

    // A weak face must also be a plausible REAL face: its fused box must lie within the
    // distance that 95% of held-out FER2013 faces satisfy. The eye-pair test alone accepts
    // almost any textured patch (foliage, stone), so without this a persistent texture
    // cluster could be "rescued" as a face.
    if (verifier_.isValid() && config_.enableFaceSpaceVerification &&
        config_.enableTwoClassVerification) {
      if (verifier_.logLikelihoodRatio(gray, fused.x, fused.y, fused.width, fused.height) <
          config_.llrAcceptThreshold) {
        continue;
      }
    } else if (faceSpace_.isValid() && config_.enableFaceSpaceVerification &&
               faceSpace_.acceptanceDistance() > 0.0 &&
               faceSpace_.normalizedDistance(gray, fused.x, fused.y, fused.width, fused.height) >
                   faceSpace_.acceptanceDistance()) {
      continue;
    }

    // Do not duplicate, split or nest inside a detection that already exists.
    // A smaller weak cluster centred within the (margin-expanded) footprint of a
    // larger accepted face is a sub-feature of that face (chin, beard, neck,
    // hair), not a second person.
    //
    // The reverse geometry also happens: a much *smaller* box the strong path
    // already accepted can itself turn out to be a sub-feature (chin, ear,
    // a patch of background) of the true face that this weak, eye-verified
    // cluster represents. Two genuine faces are never nested one inside the
    // other, so an accepted box whose center falls inside a fused cluster
    // many times its area is superseded (replaced) rather than treated as a
    // blocking clash. This mirrors the *existing* standard just above for the
    // opposite case (smaller weak cluster inside a bigger accepted face):
    // center-containment, not a strict overlap-area fraction — confidence-
    // weighted fusion pulls the box toward the strongest-scoring sub-region
    // (eyes/nose), so a genuine face's fused box can legitimately fall a bit
    // short of the chin/hairline without invalidating the match.
    const int cx = fused.x + fused.width / 2;
    const int cy = fused.y + fused.height / 2;
    bool clashes = false;
    std::vector<size_t> superseded;
    for (size_t ai = 0; ai < accepted.size(); ++ai) {
      const auto &a = accepted[ai];
      const int ax = a.box.x + a.box.width / 2;
      const int ay = a.box.y + a.box.height / 2;

      const bool overlaps = fused.intersectionOverUnion(a.box) > 0.15 ||
                            a.box.contains(cx, cy) || fused.contains(ax, ay);

      if (overlaps) {
        const bool engulfsAccepted = fused.area() >= 3 * std::max(1, a.box.area()) &&
                                     fused.contains(ax, ay);
        if (engulfsAccepted) {
          superseded.push_back(ai);
          continue;
        }
        clashes = true;
        break;
      }
      if (fused.area() < a.box.area()) {
        const int mx = static_cast<int>(std::round(0.35 * a.box.width));
        const int my = static_cast<int>(std::round(0.35 * a.box.height));
        if (cx >= a.box.x - mx && cx < a.box.x + a.box.width + mx &&
            cy >= a.box.y - my && cy < a.box.y + a.box.height + my) {
          clashes = true;
          break;
        }
      }
    }
    if (clashes) {
      continue;
    }
    // Remove superseded fragments highest-index-first so earlier indices stay valid.
    for (auto it = superseded.rbegin(); it != superseded.rend(); ++it) {
      accepted.erase(accepted.begin() + static_cast<long>(*it));
    }

    double conf = peak * eyeM;
    if (config_.enableMirrorSymmetry) {
      conf *= mirrorSymmetryMultiplier(gray, fused);
    }
    fused.confidence = conf;
    accepted.emplace_back(fused, conf, cl.members.front().pyramidLevel,
                          cl.members.front().scale);
  }
}

} // namespace fer