CXX       := clang++
METALCPP  ?= third_party/metal-cpp
CXXFLAGS  ?= -std=c++20 -O3 -Wall -Wextra -Wno-unused-parameter
CPPFLAGS  := -isystem $(METALCPP) -Isrc -Ihost
LDLIBS    := -framework Metal -framework Foundation -framework QuartzCore -framework Accelerate
METAL     := xcrun -sdk macosx metal
METALLIB  := xcrun -sdk macosx metallib
MTLFLAGS  ?= -std=metal4.1 -O3 -Isrc

SRC       := $(wildcard src/*.cpp) host/safetensors.cpp host/wav.cpp
OBJ       := $(SRC:%.cpp=build/obj/%.o)

all: build/ears build/ears.metallib

build/obj/%.o: %.cpp $(wildcard src/*.h host/*.h)
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

build/air/%.air: kernels/%.metal src/params.h
	@mkdir -p $(@D)
	$(METAL) $(MTLFLAGS) -c $< -o $@

build/ears.metallib: build/air/ears.air
	$(METALLIB) $^ -o $@

build/ears: $(OBJ)
	$(CXX) $(CXXFLAGS) $^ $(LDLIBS) -o $@

clean:
	rm -rf build

.PHONY: all clean
