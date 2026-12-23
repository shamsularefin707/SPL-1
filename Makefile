#  make                build everything
#  make test           image processing tests
#  make test_detection face detection tests (takes a few minutes)
#  make run            image processing demo
#  make run_detection  detect faces in the local test photos
#  make evaluate       detection benchmark
#  make report         per-image TP/FP report
#  make clean          delete everything the build created
#
#  Windows cmd or PowerShell with MinGW: use `mingw32-make` (clean: `mingw32-make clean-win`)

CXX      ?= g++
CXXFLAGS ?= -std=c++17 -Wall -Wextra -Wpedantic -O3
CPPFLAGS += -Isrc
DEPFLAGS  = -MMD -MP

ifeq ($(OS),Windows_NT)
  EXE := .exe
else
  EXE :=
endif

BUILD_DIR = build

IMAGE_NAMES = Image ImageLoader Grayscale Resize Contrast Histogram \
              Normalization Rotate TextRender
DETECTION_NAMES = BoundingBox DetectionResult ImagePyramid FaceTemplate \
                  Similarity SlidingWindow NonMaximumSuppression FaceDetector \
                  Evaluation FaceExtractor FaceSpaceModel FaceVerifier
MATH_NAMES = PCA MatrixUtils

IMAGE_OBJS = $(IMAGE_NAMES:%=$(BUILD_DIR)/image_%.o)
DETECTION_OBJS = $(IMAGE_OBJS) $(DETECTION_NAMES:%=$(BUILD_DIR)/detection_%.o) \
                 $(MATH_NAMES:%=$(BUILD_DIR)/expression_%.o)

IMAGE_PROGRAMS = fer_image_demo$(EXE) fer_image_tests$(EXE)
DETECTION_PROGRAMS = fer_detection_runner$(EXE) fer_detection_tests$(EXE) \
                     fer_evaluation$(EXE) fer_eval_report$(EXE) \
                     fer_train_face_space$(EXE)
PROGRAMS = $(IMAGE_PROGRAMS) $(DETECTION_PROGRAMS)

.PHONY: all test test_detection run run_detection evaluate report face_space_model clean clean-win

all: $(PROGRAMS)

$(BUILD_DIR):
	mkdir $(BUILD_DIR)

$(BUILD_DIR)/image_%.o: src/image/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(DEPFLAGS) -c $< -o $@

$(BUILD_DIR)/detection_%.o: src/detection/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(DEPFLAGS) -c $< -o $@

$(BUILD_DIR)/expression_%.o: src/expression/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(DEPFLAGS) -c $< -o $@

fer_image_demo$(EXE): src/main.cpp $(IMAGE_OBJS)
fer_image_tests$(EXE): tests/test_image_processing.cpp $(IMAGE_OBJS)
fer_detection_runner$(EXE): src/main_face_detection.cpp $(DETECTION_OBJS)
fer_detection_tests$(EXE): tests/test_face_detection.cpp $(DETECTION_OBJS)
fer_evaluation$(EXE): src/main_evaluation.cpp $(DETECTION_OBJS)
fer_eval_report$(EXE): src/main_eval_report.cpp $(DETECTION_OBJS)
fer_train_face_space$(EXE): src/main_train_face_space.cpp $(DETECTION_OBJS)

$(PROGRAMS):
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@

test: fer_image_tests$(EXE)
	./fer_image_tests$(EXE)

test_detection: fer_detection_tests$(EXE)
	./fer_detection_tests$(EXE)

run: fer_image_demo$(EXE)
	./fer_image_demo$(EXE)

run_detection: fer_detection_runner$(EXE)
	./fer_detection_runner$(EXE)

evaluate: fer_evaluation$(EXE)
	./fer_evaluation$(EXE)

report: fer_eval_report$(EXE)
	./fer_eval_report$(EXE) data/face_detection/ground_truth.txt
	./fer_eval_report$(EXE) data/face_detection/heldout/ground_truth.txt

# Overwrites the two files in models/. Needs the FER2013 training faces and the non-face photos.
face_space_model: fer_train_face_space$(EXE)
	./fer_train_face_space$(EXE) data/expression_recognition/train models/face_space.bin 20 40 data/face_detection/negatives models/nonface_space.bin 12 8

clean:
	rm -rf $(BUILD_DIR) $(PROGRAMS) sample_input.bmp demo_*.bmp temp_test_bmp

clean-win:
	-if exist $(BUILD_DIR) rmdir /s /q $(BUILD_DIR)
	-del /q $(PROGRAMS) sample_input.bmp demo_*.bmp 2>NUL
	-if exist temp_test_bmp rmdir /s /q temp_test_bmp

-include $(DETECTION_OBJS:.o=.d)
