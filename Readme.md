# FaceMatrix (SPL-1)

A C++17 implementation of image preprocessing, face detection and PCA for a facial expression recognition project at IIT, University of Dhaka. The source uses the C++ standard library rather than OpenCV or Eigen.

## Repository structure

```text
src/
  image/        BMP I/O, grayscale, resizing, contrast, histogram,
                normalization, rotation and text rendering
  detection/    Image pyramid, sliding windows, face templates,
                similarity, bounding boxes, NMS, face verification,
                extraction and evaluation
  expression/   Matrix utilities and PCA
  main.cpp      Image preprocessing demo
tests/
  test_image_processing.cpp
Makefile
```

The root also contains the project proposal, proposal form and reference paper.

## Current status

- Image preprocessing is integrated into the demo and has eight test suites.
- Face detection source includes multi-scale template matching, candidate filtering, non-maximum suppression and eigenspace verification.
- Matrix and PCA implementations are present. Expression classification is not integrated into the demo.
- The supplied Makefile builds the image-processing demo and tests only. Detection and PCA sources are not linked into those targets. Training datasets, trained model binaries and standalone training/evaluation executables are not included in this snapshot.

## Build and run

Requires a C++17 compiler and GNU Make. On Linux or MSYS2:

```sh
make
make test
make run
```

To process a BMP image instead of the built-in synthetic sample:

```sh
./fer_image_demo photo.bmp
```

The demo converts the input to grayscale, resizes it to 132 × 132, stretches contrast and equalizes the histogram. Intermediate images are saved as `demo_*.bmp` in the working directory. Convert JPEG or PNG inputs to BMP before running the demo.

Use `make clean` to remove generated files. On Windows with MinGW, use `mingw32-make` and `mingw32-make clean-win` in cmd or PowerShell.

## Reference

The research paper used for the project is included as `FER_Tawhid_Sir.pdf`.

## Author

Md. Shamsul Arefin, BSSE, Institute of Information Technology, University of Dhaka.
