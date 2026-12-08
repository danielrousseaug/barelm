CXX      ?= c++
CXXFLAGS ?= -O3 -mcpu=native
FLAGS    := -std=c++20 -Wall -Wextra -pthread $(CXXFLAGS)

LIB   := $(filter-out src/main.cpp,$(wildcard src/*.cpp))
OBJ   := $(LIB:src/%.cpp=build/%.o)
MODELS := models/smollm2-360m

all: build/barelm

build/barelm: build/main.o $(OBJ)
	$(CXX) $(FLAGS) $^ -o $@

build/test_%: build/tests/test_%.o $(OBJ)
	$(CXX) $(FLAGS) $^ -o $@

build/bandwidth: bench/bandwidth.cpp build/threadpool.o
	$(CXX) $(FLAGS) -Isrc $^ -o $@

# The scalar reference must really be scalar.
build/kernels_scalar.o build/ops_scalar.o: FLAGS += -fno-vectorize -fno-slp-vectorize

build/%.o: src/%.cpp | build/tests
	$(CXX) $(FLAGS) -MMD -c $< -o $@
build/tests/%.o: tests/%.cpp | build/tests
	$(CXX) $(FLAGS) -Isrc -MMD -c $< -o $@
build/tests:
	mkdir -p $@

# `make -j test` runs these side by side. Only test-kernels works without a model.
test: test-kernels test-tokenizer test-scalar test-neon test-packed
test-kernels: build/test_kernels
	$<
test-tokenizer: build/test_tokenizer
	$< $(MODELS)-q8_0.gguf tests/golden/tokens.txt
test-scalar test-neon test-packed: test-%: build/test_logits
	$< $(MODELS)-f32.gguf tests/golden/logits.bin $*

model: build/barelm
	scripts/get_model.sh

clean:
	rm -rf build

.PHONY: all test model clean test-kernels test-tokenizer test-scalar test-neon test-packed
.SECONDARY:
-include $(wildcard build/*.d build/tests/*.d)
