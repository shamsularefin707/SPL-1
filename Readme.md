# FaceMatrix (SPL-1)

FaceMatrix is my Software Project Lab 1 project at IIT, University of Dhaka. It finds faces in BMP photos and is meant to recognise their expressions, following Tawhid et al. (2012). It is written in C++17 with only the standard library (no OpenCV or Eigen).

## Status

| Module | In this repository |
|---|---|
| Image processing | Yes, with a demo and tests |
| Face detection | Yes, with trained models, runner, evaluation and tests |
| Expression recognition | Not yet. A working version exists but has not been added here. Only the PCA and matrix code is included, because the detector uses it |

## How detection works

1. Shrink the photo step by step (image pyramid) and slide a 32 × 32 window over each level.
2. Compare each window with face templates (ZNCC) and check the brightness pattern of eyes, nose, cheeks and mouth.
3. Reject windows that do not fit the PCA face space.
4. Merge overlapping boxes and remove boxes on parts of a face.
5. Compare each remaining box with a face model and a non-face model, and drop it if it looks more like background.

The photo is also scanned rotated by ±20° to find tilted faces.

## Folders

```text
src/image/        BMP reading and writing, preprocessing, rotation, text
src/detection/    face detector
src/expression/   PCA and matrix code used by the detector
src/main*.cpp     programs
models/           trained face and non-face models
data/             test photos with marked faces
docs/             notes on the detector
tests/            tests
```

## Build and run

Needs a C++17 compiler and GNU Make.

```sh
make
make test
./fer_detection_runner photo.bmp
```

The runner saves the photo with boxes drawn on it under `test_output/face_detection/`. Convert JPEG or PNG photos to BMP first. Run the programs from the main folder so that they can find `models/`.

| Command | What it does |
|---|---|
| `make test` | image processing tests |
| `make test_detection` | face detection tests, takes a few minutes |
| `make run_detection` | detects faces in all the photos in `data/face_detection/` |
| `make report` | lists correct and false detections for each photo |
| `make evaluate` | full comparison of detector settings, slow |

`make face_space_model` retrains the models. It needs the FER2013 training faces and a set of photos without faces, which are too large for this repository. The trained models are already in `models/`.

On Windows with MinGW, use `mingw32-make`, and `mingw32-make clean-win` to clean.

## Detection results

A detection counts as correct when its IoU with the marked face is at least 0.35.

| Photos | Correct | False | Missed | F1 |
|---|---|---|---|---|
| Development set (13 photos, 21 faces) | 19 | 2 | 2 | 0.905 |
| Held-out set (4 photos, 3 faces) | 2 | 3 | 1 | 0.500 |

The development photos were used for tuning, so that score is optimistic. The held-out set is very small. Strongly tilted faces and profiles are often missed. More details are in [docs/FACE_DETECTION.md](docs/FACE_DETECTION.md).

## Reference

N. A. Tawhid, N. U. Laskar and H. Ali, "A Vision-based Facial Expression Recognition and Adaptation System from Video Stream", *International Journal of Machine Learning and Computing*, Vol. 2, No. 5, October 2012.

## Author

Md. Shamsul Arefin, BSSE, Institute of Information Technology, University of Dhaka.
