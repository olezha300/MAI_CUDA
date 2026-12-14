#include <climits>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

constexpr int maxCount = 16000000;
constexpr int tileSize = 4096;
constexpr int warpWidth = 32;
constexpr int gridBlocks = 256;
constexpr int blockThreads = 256;

static_assert(sizeof(int) == 4, "The binary format requires 32-bit int");
static_assert(blockThreads % warpWidth == 0 && tileSize % blockThreads == 0,
              "Each warp must process complete groups of elements");

void checkCuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

class DeviceBuffer {
public:
  explicit DeviceBuffer(int count) {
    checkCuda(cudaMalloc(&data, count * sizeof(int)));
  }

  ~DeviceBuffer() { cudaFree(data); }

  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;

  int *get() const { return data; }

private:
  int *data = nullptr;
};

__device__ void compareExchange(int &left, int &right,
                                bool ascending) { // полуочиститель
  const int a = left;
  const int b = right;
  left = ascending ? min(a, b) : max(a, b);
  right = ascending ? max(a, b) : min(a, b);
}

__device__ int mergeWarp(int value, int index, int distance, bool ascending) {
  for (; distance > 0; distance >>= 1) {
    const int other = __shfl_xor_sync(0xffffffffu, value, distance);
    const bool lower = (index & distance) == 0;
    value = lower == ascending ? min(value, other) : max(value, other);
  }
  return value;
}

__global__ void sortTiles(int *data, int count, int tileCount) {
  __shared__ int values[tileSize];
  const int thread = threadIdx.x;

  for (int tile = blockIdx.x; tile < tileCount; tile += gridDim.x) {
    int *destination =
        data + tile * tileSize; // первый элемент текущего блока данных
    const int remaining = count - tile * tileSize;
    for (int index = thread; index < tileSize; index += blockDim.x) {
      int value = index < remaining ? destination[index] : INT_MAX;
      for (int width = 2; width <= warpWidth;
           width <<= 1) { // Здесь сортируются группы элементов, размер которых
                          // не превышает одного варпа
        value = mergeWarp(value, index, width >> 1, (index & width) == 0);
      }
      values[index] = value;
    }
    __syncthreads();

    for (int width = 2 * warpWidth; width <= tileSize; width <<= 1) {
      for (int distance = width >> 1; distance >= warpWidth; distance >>= 1) {
        for (int pair = thread; pair < tileSize / 2; pair += blockDim.x) {
          const int left =
              pair + (pair & -distance); // нужно для непересекающихся пар
          compareExchange(values[left], values[left + distance],
                          (left & width) == 0);
        }
        __syncthreads();
      }
      for (int index = thread; index < tileSize; index += blockDim.x) {
        values[index] = mergeWarp(values[index], index, warpWidth / 2,
                                  (index & width) == 0);
      }
      __syncthreads();
    }

    for (int index = thread; index < tileSize; index += blockDim.x) {
      destination[index] = values[index];
    }
    __syncthreads();
  }
}

__global__ void mergeNeighbors(int *data, int pairCount, int parity) {
  __shared__ int lower[tileSize];
  __shared__ int upper[tileSize];
  __shared__ int
      boundary[4]; // содержит граничные значения двух отсортированных блоков.
  const int thread = threadIdx.x;

  for (int pair = blockIdx.x; pair < pairCount; pair += gridDim.x) {
    int *left = data + (2 * pair + parity) *
                           tileSize; // определения адреса левого блока данных.
    int *right = left + tileSize;

    if (thread == 0) {
      boundary[0] = left[0];
      boundary[1] = left[tileSize - 1];
      boundary[2] = right[0];
      boundary[3] = right[tileSize - 1];
    }
    __syncthreads();
    const bool ordered = boundary[1] <= boundary[2];
    const bool reversed = boundary[3] <= boundary[0];
    __syncthreads();
    if (ordered) {
      continue;
    }
    if (reversed) {
      for (int index = thread; index < tileSize; index += blockDim.x) {
        const int value = left[index];
        left[index] = right[index];
        right[index] = value;
      }
      continue;
    }

    for (int index = thread; index < tileSize; index += blockDim.x) {
      const int a = left[index];
      const int b = right[tileSize - 1 - index];
      lower[index] = min(a, b);
      upper[index] = max(a, b);
    }
    __syncthreads();

    for (int distance = tileSize / 2; distance >= warpWidth; distance >>= 1) {
      for (int comparator = thread; comparator < tileSize / 2;
           comparator += blockDim.x) {
        const int first = comparator + (comparator & -distance);
        compareExchange(lower[first], lower[first + distance], true);
        compareExchange(upper[first], upper[first + distance], true);
      }
      __syncthreads();
    }

    for (int index = thread; index < tileSize; index += blockDim.x) {
      left[index] = mergeWarp(lower[index], index, warpWidth / 2, true);
      right[index] = mergeWarp(upper[index], index, warpWidth / 2, true);
    }
    __syncthreads();
  }
}

void sortOnGpu(std::vector<int> &values) {
  if (values.empty()) {
    return;
  }

  const int count = static_cast<int>(values.size());
  const int tileCount = (count + tileSize - 1) / tileSize;
  DeviceBuffer device(tileCount * tileSize);
  const std::size_t bytes = values.size() * sizeof(int);

  checkCuda(
      cudaMemcpy(device.get(), values.data(), bytes, cudaMemcpyHostToDevice));
  sortTiles<<<gridBlocks, blockThreads>>>(device.get(), count, tileCount);
  checkCuda(cudaGetLastError());

  for (int phase = 0; phase < tileCount && tileCount > 1; ++phase) {
    const int parity = phase & 1;
    const int pairCount = (tileCount - parity) / 2;
    if (pairCount > 0) {
      mergeNeighbors<<<gridBlocks, blockThreads>>>(device.get(), pairCount,
                                                   parity);
      checkCuda(cudaGetLastError());
    }
  }
  checkCuda(
      cudaMemcpy(values.data(), device.get(), bytes, cudaMemcpyDeviceToHost));
}

int main() {
  try {
    std::int32_t count;
    if (std::fread(&count, sizeof(count), 1, stdin) != 1) {
      throw std::runtime_error("cannot read the number of elements");
    }
    if (count < 0 || count > maxCount) {
      throw std::runtime_error("invalid number of elements");
    }
    std::vector<int> values(count);
    if (!values.empty() && std::fread(values.data(), sizeof(int), values.size(),
                                      stdin) != values.size()) {
      throw std::runtime_error("cannot read the input array");
    }

    sortOnGpu(values);

    if ((!values.empty() &&
         std::fwrite(values.data(), sizeof(int), values.size(), stdout) !=
             values.size()) ||
        std::fflush(stdout) != 0) {
      throw std::runtime_error("cannot write the sorted array");
    }
  } catch (const std::exception &error) {
    std::fprintf(stderr, "ERROR: %s\n", error.what());
  }
  return 0;
}
