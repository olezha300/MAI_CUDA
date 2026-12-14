#include <cuda_runtime.h>
#include <iomanip>
#include <iostream>
#include <vector>

__global__ void elementwise_multiply(const double *a, const double *b,
                                     double *c, size_t n) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    c[idx] = a[idx] * b[idx];
  }
}

int main() {
  std::ios_base::sync_with_stdio(false);
  std::cin.tie(NULL);

  size_t n;
  if (!(std::cin >> n) || n == 0) {
    return 0;
  }

  std::vector<double> h_a(n);
  std::vector<double> h_b(n);
  std::vector<double> h_c(n);

  for (size_t i = 0; i < n; ++i) {
    std::cin >> h_a[i];
  }
  for (size_t i = 0; i < n; ++i) {
    std::cin >> h_b[i];
  }

  double *d_a = nullptr;
  double *d_b = nullptr;
  double *d_c = nullptr;

  size_t bytes = n * sizeof(double);

  cudaMalloc(&d_a, bytes);
  cudaMalloc(&d_b, bytes);
  cudaMalloc(&d_c, bytes);

  cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice);

  int threadsPerBlock = 256;
  int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;

  elementwise_multiply<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c, n);

  cudaDeviceSynchronize();

  cudaMemcpy(h_c.data(), d_c, bytes, cudaMemcpyDeviceToHost);

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);

  std::cout << std::scientific << std::setprecision(10);
  for (size_t i = 0; i < n; ++i) {
    std::cout << h_c[i] << (i + 1 == n ? "" : " ");
  }

  return 0;
}