#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/extrema.h>

constexpr int maxOrder = 10000;
constexpr int panelWidth = 32;
constexpr int lineBlocks = 64;
constexpr int lineThreads = 128;
const dim3 matrixGrid(32, 16);
const dim3 matrixBlock(32, 8);

void checkCuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

class DeviceBuffer {
public:
  explicit DeviceBuffer(std::size_t count) {
    checkCuda(cudaMalloc(&data, count * sizeof(double)));
  }

  ~DeviceBuffer() { cudaFree(data); }

  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;

  double *get() const { return data; }

private:
  double *data = nullptr;
};

struct AbsLess {
  __host__ __device__ bool operator()(double left, double right) const {
    return fabs(left) < fabs(right);
  }
};

__global__ void setIdentity(double *right, int n) {
  for (int col = blockIdx.y * blockDim.y + threadIdx.y; col < n;
       col += gridDim.y * blockDim.y) {
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < n;
         row += gridDim.x * blockDim.x) {
      right[col * n + row] = row == col ? 1.0 : 0.0;
    }
  }
}

__global__ void swapAndNormalize(double *matrix, int n, int begin, int end,
                                 int k, int pivotRow, double pivot) {
  for (int col = begin + blockIdx.x * blockDim.x + threadIdx.x; col < 2 * n;
       col += gridDim.x * blockDim.x) {
    double *column = matrix + col * n;
    if (k != pivotRow) {
      const double previous = column[k];
      column[k] = column[pivotRow];
      column[pivotRow] = previous;
    }
    if (col > k && col < end) {
      column[k] /= pivot;
    }
  }
}

__global__ void eliminatePanel(double *matrix, int n, int end, int k) {
  for (int col = k + 1 + blockIdx.y * blockDim.y + threadIdx.y; col < end;
       col += gridDim.y * blockDim.y) {
    const double pivotValue = matrix[col * n + k];
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < n;
         row += gridDim.x * blockDim.x) {
      if (row != k) {
        double &value = matrix[col * n + row];
        value = fma(-matrix[k * n + row], pivotValue, value);
      }
    }
  }
}

__global__ void computePivotRows(const double *matrix, double *pivotRows, int n,
                                 int begin, int end) {
  for (int col = end + blockIdx.x * blockDim.x + threadIdx.x; col < 2 * n;
       col += gridDim.x * blockDim.x) {
    double *values = pivotRows + (col - end) * panelWidth;
    for (int k = begin; k < end; ++k) {
      double value = matrix[col * n + k];
      for (int prev = begin; prev < k; ++prev) {
        value = fma(-matrix[prev * n + k], values[prev - begin], value);
      }
      values[k - begin] = value / matrix[k * n + k];
    }
  }
}

__global__ void updateRemaining(double *matrix, const double *pivotRows, int n,
                                int begin, int end) {
  for (int col = end + blockIdx.y * blockDim.y + threadIdx.y; col < 2 * n;
       col += gridDim.y * blockDim.y) {
    const double *values = pivotRows + (col - end) * panelWidth;
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < n;
         row += gridDim.x * blockDim.x) {
      double &element = matrix[col * n + row];
      double value = element;
      int first = begin;
      if (row >= begin && row < end) {
        value = values[row - begin];
        first = row + 1;
      }
      for (int k = first; k < end; ++k) {
        value = fma(-matrix[k * n + row], values[k - begin], value);
      }
      element = value;
    }
  }
}

void invert(std::vector<double> &host, int n) {
  const std::size_t count = host.size();
  DeviceBuffer augmented(2 * count);
  DeviceBuffer pivotRows(static_cast<std::size_t>(2 * n) * panelWidth);
  double *matrix = augmented.get();
  double *right = matrix + count;

  checkCuda(cudaMemcpy(matrix, host.data(), count * sizeof(double),
                       cudaMemcpyHostToDevice));
  setIdentity<<<matrixGrid, matrixBlock>>>(right, n);
  checkCuda(cudaGetLastError());

  for (int begin = 0; begin < n; begin += panelWidth) {
    const int end = begin + panelWidth < n ? begin + panelWidth : n;
    for (int k = begin; k < end; ++k) {
      const auto column = thrust::device_pointer_cast(matrix + k * n);
      const auto best = thrust::max_element(column + k, column + n, AbsLess{});
      const int pivotRow = static_cast<int>(best - column);
      double pivot;
      checkCuda(cudaMemcpy(&pivot, matrix + k * n + pivotRow, sizeof(pivot),
                           cudaMemcpyDeviceToHost));
      if (pivot == 0.0 || !std::isfinite(pivot)) {
        throw std::runtime_error("invalid pivot in column " +
                                 std::to_string(k + 1));
      }

      swapAndNormalize<<<lineBlocks, lineThreads>>>(matrix, n, begin, end, k,
                                                    pivotRow, pivot);
      checkCuda(cudaGetLastError());
      if (k + 1 < end) {
        eliminatePanel<<<matrixGrid, matrixBlock>>>(matrix, n, end, k);
        checkCuda(cudaGetLastError());
      }
    }
    computePivotRows<<<lineBlocks, lineThreads>>>(matrix, pivotRows.get(), n,
                                                  begin, end);
    checkCuda(cudaGetLastError());
    updateRemaining<<<matrixGrid, matrixBlock>>>(matrix, pivotRows.get(), n,
                                                 begin, end);
    checkCuda(cudaGetLastError());
  }

  checkCuda(cudaMemcpy(host.data(), right, count * sizeof(double),
                       cudaMemcpyDeviceToHost));
}

int main() {
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);

  try {
    int n;
    if (!(std::cin >> n) || n < 1 || n > maxOrder) {
      throw std::runtime_error("invalid matrix order");
    }
    std::vector<double> matrix(static_cast<std::size_t>(n) * n);
    for (int row = 0; row < n; ++row) {
      for (int col = 0; col < n; ++col) {
        double &value = matrix[col * n + row];
        if (!(std::cin >> value) || !std::isfinite(value)) {
          throw std::runtime_error("invalid matrix element");
        }
      }
    }

    invert(matrix, n);
    for (double value : matrix) {
      if (!std::isfinite(value)) {
        throw std::runtime_error("inverse contains a non-finite element");
      }
    }

    std::cout << std::scientific << std::setprecision(10);
    for (int row = 0; row < n; ++row) {
      for (int col = 0; col < n; ++col) {
        if (col != 0) {
          std::cout << ' ';
        }
        std::cout << matrix[col * n + row];
      }
      std::cout << '\n';
    }
  } catch (const std::exception &error) {
    std::cerr << "ERROR: " << error.what() << '\n';
  }
  return 0;
}
