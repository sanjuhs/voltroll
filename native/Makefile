# Build products stay in BUILD. Use absolute paths for BUILD and NVIDIA.
BUILD ?= $(CURDIR)/build
NVIDIA ?= $(BUILD)/sdk/nvidia
CUDA ?= $(NVIDIA)/cuda_runtime
NVCC ?= $(NVIDIA)/cuda_nvcc
CUDSS ?= $(NVIDIA)/cu12
CUBLAS ?= $(NVIDIA)/cublas
NGSPICE ?= ngspice
CPPFLAGS += -I.
CXXFLAGS += -O2 -Wall -Wextra -std=c++17
CFLAGS += -O2 -Wall -Wextra -std=c11
GPU_ENV = LD_LIBRARY_PATH="$(CUDSS)/lib:$(CUDA)/lib:$(CUBLAS)/lib:$${LD_LIBRARY_PATH:-/usr/lib}" VOLTROLL_LINEAR="$(BUILD)/libvoltroll_cudss.so"
TEST_ENV = VOLTROLL_LINEAR="$(BUILD)/test_backend.so"

.PHONY: test cuda test-ngspice test-cuda test-cuda-ngspice
test: $(BUILD)/test_lookup $(BUILD)/test_rows $(BUILD)/test_backend.so $(BUILD)/test_host $(BUILD)/test_pattern $(BUILD)/test_correct
	$(BUILD)/test_lookup
	$(BUILD)/test_rows
	$(BUILD)/test_correct
	$(BUILD)/test_pattern
	$(TEST_ENV) $(BUILD)/test_host
	$(TEST_ENV) VR_TEST_INJECT=wrong $(BUILD)/test_host 1
	$(TEST_ENV) VR_TEST_INJECT=nan $(BUILD)/test_host 1
	$(TEST_ENV) VR_TEST_INJECT=refuse $(BUILD)/test_host 0
	VOLTROLL_LINEAR="$(BUILD)/absent.so" $(BUILD)/test_host 0

cuda: $(BUILD)/libvoltroll_cudss.so
.PHONY: cuda-reuse
cuda-reuse: $(BUILD)/libvoltroll_cudss_reuse.so

$(BUILD)/test_correct: tests/test_correct.cpp correct.hpp pattern.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o "$@"

test-ngspice: test
	python3 tests/check_ngspice.py "$(NGSPICE)" "$(BUILD)/test_backend.so"

test-cuda: cuda $(BUILD)/test_host
	$(GPU_ENV) $(BUILD)/test_host

test-cuda-ngspice: test-cuda
	$(GPU_ENV) python3 tests/check_ngspice.py "$(NGSPICE)" "$(BUILD)/libvoltroll_cudss.so" --gpu

$(BUILD):
	mkdir -p "$@"

$(BUILD)/test_lookup: tests/test_lookup.c vr_lookup.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< -o "$@"

$(BUILD)/test_rows: tests/test_rows.c vr_rows.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< -o "$@"

$(BUILD)/test_host: tests/test_host.c vr_host.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< -ldl -lm -o "$@"

$(BUILD)/test_pattern: tests/test_pattern.cpp pattern.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o "$@"

$(BUILD)/test_backend.so: tests/test_backend.cpp pattern.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -shared -fPIC $< -o "$@"

$(BUILD)/libvoltroll_cudss_reuse.so: CPPFLAGS += -DVR_CUDSS_CORRECT
$(BUILD)/libvoltroll_cudss.so $(BUILD)/libvoltroll_cudss_reuse.so: cudss.cpp pattern.hpp correct.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -shared -fPIC -I$(CUDSS)/include -I$(CUDA)/include \
	  -I$(NVCC)/include $< -L$(CUDSS)/lib -L$(CUDA)/lib -l:libcudss.so.0 -l:libcudart.so.12 -o "$@"
