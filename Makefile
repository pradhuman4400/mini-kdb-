CXX      ?= g++
IS_CLANG := $(findstring clang,$(shell $(CXX) --version 2>/dev/null))
INC      := -Iinclude
COMMON   := -std=c++17 -O3 -fPIC -Wall -Wextra -Wno-unused-parameter -DNDEBUG $(INC)
SCALAR_ARCH := -march=x86-64 -mno-avx -mno-avx2 -mno-fma -ffp-contract=off
ifeq ($(strip $(IS_CLANG)),)
SCALAR   := $(COMMON) $(SCALAR_ARCH) -fno-tree-vectorize -fno-tree-slp-vectorize
else
SCALAR   := $(COMMON) $(SCALAR_ARCH) -fno-vectorize -fno-slp-vectorize
endif
AUTOVEC  := $(COMMON) -march=native
AVX2     := $(COMMON) -mavx2 -mfma -mbmi -mbmi2 -mlzcnt -mpopcnt -mtune=native
LDFLAGS  := -O3 -pthread

LIB_OBJS := build/platform.o build/thread_pool.o build/cpu_features.o build/codec_scalar.o build/codec_avx2.o \
            build/column.o build/table.o build/wal.o build/hdb.o build/lockfree_ingest.o build/feed_bridge.o build/server.o \
            build/kernels_scalar.o build/kernels_autovec.o build/kernels_avx2.o build/kernels_avx512.o build/kernels_mt.o \
            build/generator.o build/query_parser.o build/query_exec.o build/c_api.o

ASAN_FLAGS := -std=c++17 -O1 -g -fPIC -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wno-unused-parameter $(INC)
TSAN_FLAGS := -std=c++17 -O1 -g -fPIC -fsanitize=thread -fno-omit-frame-pointer -Wall -Wextra -Wno-unused-parameter $(INC)
ASAN_SRCS  := src/platform.cpp src/thread_pool.cpp src/cpu_features.cpp src/codec_scalar.cpp src/column.cpp \
              src/table.cpp src/wal.cpp src/hdb.cpp src/lockfree_ingest.cpp src/feed_bridge.cpp src/server.cpp \
              src/kernels_scalar.cpp src/kernels_autovec.cpp \
              src/kernels_avx512.cpp src/kernels_mt.cpp src/generator.cpp src/query_parser.cpp src/query_exec.cpp \
              src/c_api.cpp tests/test_main.cpp

.PHONY: all lib avx512-check asan tsan clean test

all: bin/mkdb bin/mkdb_bench bin/mkdb_tests

lib: bin/libmkdb_c.so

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
bin/libmkdb_c.so: $(LIB_OBJS) | bin
	$(CXX) -shared $^ $(LDFLAGS) -o $@

avx512-check: | build
	$(CXX) $(COMMON) -mavx512f -mavx512dq -mavx512bw -mavx512vl -c src/kernels_avx512.cpp -o build/kernels_avx512_check.o

asan: | build bin
	$(CXX) $(ASAN_FLAGS) -mavx2 -mfma -mbmi -mbmi2 -mlzcnt -mpopcnt -c src/codec_avx2.cpp -o build/codec_avx2_asan.o
	$(CXX) $(ASAN_FLAGS) -mavx2 -mfma -mbmi -mbmi2 -mlzcnt -mpopcnt -c src/kernels_avx2.cpp -o build/kernels_avx2_asan.o
	$(CXX) $(ASAN_FLAGS) $(ASAN_SRCS) build/codec_avx2_asan.o build/kernels_avx2_asan.o -pthread -o bin/mkdb_tests_asan

tsan: | build bin
	$(CXX) $(TSAN_FLAGS) -mavx2 -mfma -mbmi -mbmi2 -mlzcnt -mpopcnt -c src/codec_avx2.cpp -o build/codec_avx2_tsan.o
	$(CXX) $(TSAN_FLAGS) -mavx2 -mfma -mbmi -mbmi2 -mlzcnt -mpopcnt -c src/kernels_avx2.cpp -o build/kernels_avx2_tsan.o
	$(CXX) $(TSAN_FLAGS) $(ASAN_SRCS) build/codec_avx2_tsan.o build/kernels_avx2_tsan.o -pthread -o bin/mkdb_tests_tsan

test: bin/mkdb_tests
	./bin/mkdb_tests

clean:
	rm -rf build bin
