CXX      ?= g++
INC      := -Iinclude
COMMON   := -std=c++17 -O3 -Wall -Wextra -Wno-unused-parameter -DNDEBUG $(INC)
SCALAR   := $(COMMON) -fno-tree-vectorize -fno-tree-slp-vectorize
AUTOVEC  := $(COMMON) -march=native
AVX2     := $(COMMON) -mavx2 -mfma -mbmi -mbmi2 -mlzcnt -mpopcnt -mtune=native
LDFLAGS  := -O3 -pthread

LIB_OBJS := build/platform.o build/thread_pool.o build/cpu_features.o build/codec_scalar.o build/codec_avx2.o \
            build/column.o build/table.o build/kernels_scalar.o build/kernels_autovec.o \
            build/kernels_avx2.o build/kernels_avx512.o build/kernels_mt.o \
            build/generator.o build/query_parser.o build/query_exec.o

.PHONY: all clean test

all: bin/mkdb bin/mkdb_bench bin/mkdb_tests

build bin:
	mkdir -p $@

build/codec_scalar.o: src/codec_scalar.cpp | build
	$(CXX) $(SCALAR) -c $< -o $@
build/kernels_scalar.o: src/kernels_scalar.cpp | build
	$(CXX) $(SCALAR) -c $< -o $@
build/kernels_autovec.o: src/kernels_autovec.cpp | build
	$(CXX) $(AUTOVEC) -c $< -o $@
build/codec_avx2.o: src/codec_avx2.cpp | build
	$(CXX) $(AVX2) -c $< -o $@
build/kernels_avx2.o: src/kernels_avx2.cpp | build
	$(CXX) $(AVX2) -c $< -o $@
build/test_main.o: tests/test_main.cpp | build
	$(CXX) $(COMMON) -c $< -o $@
build/%.o: src/%.cpp | build
	$(CXX) $(COMMON) -c $< -o $@

bin/mkdb: $(LIB_OBJS) build/main.o | bin
	$(CXX) $^ $(LDFLAGS) -o $@
bin/mkdb_bench: $(LIB_OBJS) build/bench_main.o | bin
	$(CXX) $^ $(LDFLAGS) -o $@
bin/mkdb_tests: $(LIB_OBJS) build/test_main.o | bin
	$(CXX) $^ $(LDFLAGS) -o $@

test: bin/mkdb_tests
	./bin/mkdb_tests

clean:
	rm -rf build bin
