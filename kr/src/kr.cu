#include "trace.hpp"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
__global__ void renderKernel(const Scene *scene, Camera camera, Pixel *pixels,
                             Count *total) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  Count rays = 0;
  for (int k = index; k < scene->width * scene->height;
       k += gridDim.x * blockDim.x)
    pixels[k] = renderPixel(*scene, camera, k, rays);
  if (rays)
    atomicAdd(total, rays);
}
inline void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}
inline void cleanup(cudaError_t status) {
  if (status != cudaSuccess)
    fprintf(stderr, "ERROR: %s\n", cudaGetErrorString(status));
}
struct Device {
  Scene *scene = nullptr;
  Pixel *texture = nullptr;
  Pixel *output = nullptr;
  Count *total = nullptr;
  cudaEvent_t begin = nullptr, end = nullptr;
  size_t bytes = 0;
  int blocks = 256, threads = 128;
  float kernelMs = 0;
  void init(const Scene &source) {
    Scene s = source;
#ifdef BENCH
    if (const char *a = getenv("BLOCKS"))
      blocks = std::stoi(a);
    if (const char *a = getenv("THREADS"))
      threads = std::stoi(a);
    require(blocks > 0 && blocks <= 65535 && threads > 0 && threads <= 1024,
            "invalid launch");
    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, 0));
    cudaFuncAttributes attr{};
    check(cudaFuncGetAttributes(&attr, renderKernel));
    fprintf(stderr,
            "DEVICE %s CC %d.%d global %zu shared %zu constant %zu "
            "registers/block %d SM %d grid %d,%d,%d block %d,%d,%d maxThreads "
            "%d kernelMax %d regs/thread %d localBytes %zu\n",
            p.name, p.major, p.minor, p.totalGlobalMem, p.sharedMemPerBlock,
            p.totalConstMem, p.regsPerBlock, p.multiProcessorCount,
            p.maxGridSize[0], p.maxGridSize[1], p.maxGridSize[2],
            p.maxThreadsDim[0], p.maxThreadsDim[1], p.maxThreadsDim[2],
            p.maxThreadsPerBlock, attr.maxThreadsPerBlock, attr.numRegs,
            attr.localSizeBytes);
#endif
    bytes = size_t(s.width) * s.height * sizeof(Pixel);
    size_t size = size_t(s.texture.w) * s.texture.h * sizeof(Pixel);
    check(cudaMalloc(&texture, size));
    check(cudaMemcpy(texture, s.texture.data, size, cudaMemcpyHostToDevice));
    s.texture.data = texture;
    check(cudaMalloc(&scene, sizeof(Scene)));
    check(cudaMemcpy(scene, &s, sizeof(Scene), cudaMemcpyHostToDevice));
    check(cudaMalloc(&output, bytes));
    check(cudaMalloc(&total, sizeof(Count)));
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
  }
  Count render(Camera camera, Pixel *host) {
    check(cudaMemset(total, 0, sizeof(Count)));
    check(cudaEventRecord(begin));
    renderKernel<<<blocks, threads>>>(scene, camera, output, total);
    check(cudaGetLastError());
    check(cudaEventRecord(end));
    check(cudaEventSynchronize(end));
    check(cudaEventElapsedTime(&kernelMs, begin, end));
    Count rays;
    check(cudaMemcpy(host, output, bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(&rays, total, sizeof(Count), cudaMemcpyDeviceToHost));
    return rays;
  }
  ~Device() {
    if (begin)
      cleanup(cudaEventDestroy(begin));
    if (end)
      cleanup(cudaEventDestroy(end));
    if (total)
      cleanup(cudaFree(total));
    if (output)
      cleanup(cudaFree(output));
    if (scene)
      cleanup(cudaFree(scene));
    if (texture)
      cleanup(cudaFree(texture));
  }
};
#include "kr.cpp"
