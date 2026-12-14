SYSTEM := $(shell uname -s)
ifeq ($(SYSTEM),Darwin)
CXX := /usr/bin/clang++
LDLIBS := -framework OpenGL -framework GLUT
else
CXX := /usr/bin/nvcc
LDLIBS := -lGLEW -lglut -lGLU -lGL -lm
endif

lab6: lab6.cpp
	$(CXX) -std=c++17 -O3 $< -o $@ $(LDLIBS)
