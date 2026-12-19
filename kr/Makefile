NVCC ?= /usr/bin/nvcc
FLAGS = -O3 -std=c++17 -Iinclude
CUDAFLAGS = $(FLAGS) -Werror cross-execution-space-call -lm -Xptxas=-v $(ARCH)
HEADERS = $(wildcard include/*.hpp)
.PHONY: all cpu test benchmark animation package report
all: kp
cpu: kp_cpu
kp_cpu: src/kr.cpp $(HEADERS)
	$(CXX) $(FLAGS) -Wall -Wextra $< -o $@
kp kp_bench: src/kr.cu src/kr.cpp $(HEADERS)
	$(NVCC) $(CUDAFLAGS) $(if $(filter kp_bench,$@),-DBENCH) $< -o $@
unit: tests/unit.cpp $(HEADERS)
	$(CXX) $(FLAGS) -Wall -Wextra $< -o $@
test: cpu unit
	./unit
	python3 tests/test.py
benchmark: kp kp_bench
	python3 scripts/run.py full
animation: kp kp_bench
	python3 scripts/run.py final
package:
	python3 scripts/package.py
report:
	python3 scripts/report.py
kp_profile: src/kr.cpp $(HEADERS)
	$(CXX) $(FLAGS) -DBENCH $< -o $@
