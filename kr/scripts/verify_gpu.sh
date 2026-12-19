#!/usr/bin/env bash
set -euo pipefail
mkdir -p results/frames
export NVCC="${NVCC:-$(command -v nvcc)}"
{
uname -srm
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$NVCC" --version
g++ --version
lscpu
free -h
df -h .
make -B test kp kp_bench
python3 scripts/verify.py
if command -v compute-sanitizer >/dev/null; then
    mkdir -p results/sanitizer
    sed 's@results/frames/@results/sanitizer/@;s/96 54/16 10/' configs/test.txt > results/sanitizer/input.txt
    compute-sanitizer --error-exitcode 2 ./kp --gpu <results/sanitizer/input.txt 2>results/sanitizer/check.log
    cat results/sanitizer/check.log
    if grep -q '^ERROR:' results/sanitizer/check.log; then exit 1; fi
fi
} 2>&1 | tee results/verify.log
