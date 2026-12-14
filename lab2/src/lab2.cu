#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <iostream>
#include <string>
#include <vector>

#define CSC(call)                                                              \
  do {                                                                         \
    cudaError_t err = call;                                                    \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "ERROR: %s:%d: %s\n", __FILE__, __LINE__,                \
              cudaGetErrorString(err));                                        \
      exit(0);                                                                 \
    }                                                                          \
  } while (0)

__device__ float luminance(uchar4 p) {
  return 0.299f * p.x + 0.587f * p.y + 0.114f * p.z;
}

__device__ float pixel(cudaTextureObject_t tex, int x, int y) {
  return luminance(tex2D<uchar4>(tex, x, y));
}

__global__ void sobel(cudaTextureObject_t tex, uchar4 *out, int w, int h) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int idy = blockIdx.y * blockDim.y + threadIdx.y;
  int offsetx = blockDim.x * gridDim.x;
  int offsety = blockDim.y * gridDim.y;

  for (int y = idy; y < h; y += offsety) {
    for (int x = idx; x < w; x += offsetx) {
      float z11 = pixel(tex, x - 1, y - 1);
      float z12 = pixel(tex, x, y - 1);
      float z13 = pixel(tex, x + 1, y - 1);
      float z21 = pixel(tex, x - 1, y);
      float z23 = pixel(tex, x + 1, y);
      float z31 = pixel(tex, x - 1, y + 1);
      float z32 = pixel(tex, x, y + 1);
      float z33 = pixel(tex, x + 1, y + 1);

      float gx = (z13 + 2.0f * z23 + z33) - (z11 + 2.0f * z21 + z31);
      float gy = (z31 + 2.0f * z32 + z33) - (z11 + 2.0f * z12 + z13);
      float g = fminf(sqrtf(gx * gx + gy * gy), 255.0f);

      unsigned char v = (unsigned char)g;
      uchar4 src = tex2D<uchar4>(tex, x, y);
      out[y * w + x] = make_uchar4(v, v, v, src.w);
    }
  }
}

int main() {
  std::string in_path, out_path;
  if (!std::getline(std::cin, in_path) || !std::getline(std::cin, out_path)) {
    fprintf(stderr, "ERROR: failed to read file paths\n");
    return 0;
  }

  FILE *fin = fopen(in_path.c_str(), "rb");
  if (fin == NULL) {
    fprintf(stderr, "ERROR: cannot open input file %s\n", in_path.c_str());
    return 0;
  }

  int w, h;
  if (fread(&w, sizeof(int), 1, fin) != 1 ||
      fread(&h, sizeof(int), 1, fin) != 1 || w <= 0 || h <= 0) {
    fprintf(stderr, "ERROR: invalid image header\n");
    fclose(fin);
    return 0;
  }

  size_t n = (size_t)w * h;
  std::vector<uchar4> data(n);
  if (fread(data.data(), sizeof(uchar4), n, fin) != n) {
    fprintf(stderr, "ERROR: unexpected end of input file\n");
    fclose(fin);
    return 0;
  }
  fclose(fin);

  cudaChannelFormatDesc ch = cudaCreateChannelDesc<uchar4>();
  cudaArray_t arr;
  CSC(cudaMallocArray(&arr, &ch, w, h));
  CSC(cudaMemcpy2DToArray(arr, 0, 0, data.data(), w * sizeof(uchar4),
                          w * sizeof(uchar4), h, cudaMemcpyHostToDevice));

  cudaResourceDesc res_desc = {};
  res_desc.resType = cudaResourceTypeArray;
  res_desc.res.array.array = arr;

  cudaTextureDesc tex_desc = {};
  tex_desc.addressMode[0] = cudaAddressModeClamp;
  tex_desc.addressMode[1] = cudaAddressModeClamp;
  tex_desc.filterMode = cudaFilterModePoint;
  tex_desc.readMode = cudaReadModeElementType;
  tex_desc.normalizedCoords = 0;

  cudaTextureObject_t tex = 0;
  CSC(cudaCreateTextureObject(&tex, &res_desc, &tex_desc, NULL));

  uchar4 *d_out;
  CSC(cudaMalloc(&d_out, n * sizeof(uchar4)));

  sobel<<<dim3(32, 32), dim3(32, 16)>>>(tex, d_out, w, h);
  CSC(cudaGetLastError());
  CSC(cudaDeviceSynchronize());

  CSC(cudaMemcpy(data.data(), d_out, n * sizeof(uchar4),
                 cudaMemcpyDeviceToHost));

  CSC(cudaDestroyTextureObject(tex));
  CSC(cudaFreeArray(arr));
  CSC(cudaFree(d_out));

  FILE *fout = fopen(out_path.c_str(), "wb");
  if (fout == NULL) {
    fprintf(stderr, "ERROR: cannot open output file %s\n", out_path.c_str());
    return 0;
  }
  if (fwrite(&w, sizeof(int), 1, fout) != 1 ||
      fwrite(&h, sizeof(int), 1, fout) != 1 ||
      fwrite(data.data(), sizeof(uchar4), n, fout) != n) {
    fprintf(stderr, "ERROR: failed to write output file\n");
    fclose(fout);
    return 0;
  }
  fclose(fout);

  return 0;
}
