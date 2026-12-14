# Project 2 tiling workspace. Run `make` from tiling/.
#   make            default build  -> bin/mmm_bench
#   make NOVEC=1    no-vectorize   -> bin/mmm_bench_novec
#   make test       build + run tests (honours NOVEC=1)
#   BINDIR=dir BUILDDIR=dir  override output dirs (default bin, build)
#   make asm        emit assembly for naive_orders.c (both variants) and tiled.c (default) into build/asm/
CC      := clang
WARN    := -Wall -Wextra
BASE    := -O3 -mcpu=apple-m4 -std=c11 $(WARN) -DACCELERATE_NEW_LAPACK
ifeq ($(NOVEC),1)
VARIANT := novec
VEC     := -fno-vectorize -fno-slp-vectorize
SUFFIX  := _novec
else
VARIANT := default
VEC     :=
SUFFIX  :=
endif
CFLAGS  := $(BASE) $(VEC) -DBUILD_VARIANT=\"$(VARIANT)\"
LDFLAGS := -framework Accelerate
BINDIR  ?= bin
BUILDDIR ?= build
OBJDIR  := $(BUILDDIR)/$(VARIANT)
BIN     := $(BINDIR)/mmm_bench$(SUFFIX)
SRCS    := src/naive_orders.c src/tiled.c src/neon.c src/accel_ref.c src/broken.c bench/mmm_bench.c
OBJS    := $(SRCS:%.c=$(OBJDIR)/%.o)

.PHONY: all test clean asm print-flags memlat
all: $(BIN)

memlat: bin/memlat
bin/memlat: bench/memlat.c
	@mkdir -p bin
	$(CC) -O2 -mcpu=apple-m4 -std=c11 $(WARN) -o $@ $<

$(BIN): $(OBJS)
	@mkdir -p $(BINDIR)
	$(CC) $(CFLAGS) -o $@ $(OBJS) $(LDFLAGS)

$(OBJDIR)/%.o: %.c src/kernels.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -Isrc -c -o $@ $<

test: $(BIN)
	BIN=$(BIN) sh tests/run_tests.sh

asm:
	@mkdir -p build/asm
	$(CC) $(BASE) -Isrc -S -o build/asm/naive_orders_default.s src/naive_orders.c
	$(CC) $(BASE) -fno-vectorize -fno-slp-vectorize -Isrc -S -o build/asm/naive_orders_novec.s src/naive_orders.c
	$(CC) $(BASE) -Isrc -S -o build/asm/tiled_default.s src/tiled.c
	$(CC) $(BASE) -Isrc -S -o build/asm/neon_default.s src/neon.c

print-flags:
	@echo "$(CC) $(CFLAGS) | link: $(LDFLAGS)"

clean:
	rm -rf bin build
