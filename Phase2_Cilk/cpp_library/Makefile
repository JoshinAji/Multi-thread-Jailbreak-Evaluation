# Makefile — OpenCilk D&C parallel dispatcher library
#
# Targets:
#   make            → build libcilk_dispatcher.so
#   make test       → build and run the C++ unit test
#   make clean      → remove build artifacts

# ── Toolchain ─────────────────────────────────────────────────────────────────
# OpenCilk install root (override on the command line if installed elsewhere).
OPENCILK_ROOT ?= /opt/opencilk
CXX           := $(OPENCILK_ROOT)/bin/clang++

# Resolve OpenCilk's runtime directory dynamically so we don't hard-code the
# Clang version number (e.g. 19, 20, ...).
CILK_RT_DIR   := $(shell $(CXX) -print-resource-dir)/lib/darwin

CILKFLAGS := -fopencilk
CXXFLAGS  := -std=c++17 -O2 -Wall -Wextra -fPIC $(CILKFLAGS)
INCLUDES  := -I./include
# Bake an rpath so the .so can find libopencilk*.dylib at load time.
LDFLAGS   := -shared $(CILKFLAGS) -Wl,-rpath,$(CILK_RT_DIR)
LDLIBS    := -lpthread

# ── Layout ────────────────────────────────────────────────────────────────────
SRCDIR    := src
BUILDDIR  := build
LIBNAME   := libcilk_dispatcher.so

SRC := $(SRCDIR)/pair_dispatcher.cpp
OBJ := $(BUILDDIR)/pair_dispatcher.o
LIB := $(BUILDDIR)/$(LIBNAME)

.PHONY: all test clean info

all: $(LIB)
	@echo "✓ Built $(LIB)"

info:
	@echo "CXX           = $(CXX)"
	@echo "CILK_RT_DIR   = $(CILK_RT_DIR)"
	@echo "CXXFLAGS      = $(CXXFLAGS)"
	@echo "LDFLAGS       = $(LDFLAGS)"

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

$(OBJ): $(SRC) include/pair_dispatcher.hpp | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

$(LIB): $(OBJ)
	$(CXX) $(LDFLAGS) -o $@ $^ $(LDLIBS)

# ── C++ unit test ─────────────────────────────────────────────────────────────
TEST_SRC := tests/test_dispatcher.cpp
TEST_BIN := $(BUILDDIR)/test_dispatcher

test: $(LIB)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $(TEST_SRC) \
	    -L$(BUILDDIR) -lcilk_dispatcher \
	    -Wl,-rpath,$(BUILDDIR) -Wl,-rpath,$(CILK_RT_DIR) \
	    $(LDLIBS) -o $(TEST_BIN)
	@echo "Running C++ tests..."
	@DYLD_LIBRARY_PATH=$(BUILDDIR):$(CILK_RT_DIR) \
	 LD_LIBRARY_PATH=$(BUILDDIR):$(CILK_RT_DIR) $(TEST_BIN)

clean:
	rm -rf $(BUILDDIR)
