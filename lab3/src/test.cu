#include <cmath>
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

#define MAX_CLASSES 32

// Параметры классов в константной памяти: все потоки варпа одновременно
// читают один и тот же элемент -> широковещательное чтение из кэша.
__constant__ double c_avg[MAX_CLASSES][3];
__constant__ double c_inv[MAX_CLASSES][9];
__constant__ double c_logdet[MAX_CLASSES];
__constant__ int c_nc;

__device__ double score(int j, double r, double g, double b) {
  double d0 = r - c_avg[j][0];
  double d1 = g - c_avg[j][1];
  double d2 = b - c_avg[j][2];
  const double *m = c_inv[j];
  double t0 = m[0] * d0 + m[1] * d1 + m[2] * d2;
  double t1 = m[3] * d0 + m[4] * d1 + m[5] * d2;
  double t2 = m[6] * d0 + m[7] * d1 + m[8] * d2;
  return -(d0 * t0 + d1 * t1 + d2 * t2) - c_logdet[j];
}

__global__ void classify(uchar4 *data, size_t n) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t offset = (size_t)blockDim.x * gridDim.x;
  int nc = c_nc;

  for (size_t i = idx; i < n; i += offset) {
    uchar4 p = data[i];
    double r = p.x, g = p.y, b = p.z;
    int best = 0;
    double best_val = score(0, r, g, b);
    for (int j = 1; j < nc; ++j) {
      double v = score(j, r, g, b);
      if (v > best_val) {  // строгое сравнение -> при равенстве меньший номер
        best_val = v;
        best = j;
      }
    }
    data[i].w = (unsigned char)best;
  }
}

int main() {
  std::string in_path, out_path;
  if (!std::getline(std::cin, in_path) || !std::getline(std::cin, out_path)) {
    fprintf(stderr, "ERROR: failed to read file paths\n");
    return 0;
  }

  int nc;
  if (!(std::cin >> nc) || nc < 1 || nc > MAX_CLASSES) {
    fprintf(stderr, "ERROR: invalid number of classes\n");
    return 0;
  }
  std::vector<std::vector<int> > samples(nc);
  for (int j = 0; j < nc; ++j) {
    int np;
    if (!(std::cin >> np) || np < 1) {
      fprintf(stderr, "ERROR: invalid sample size for class %d\n", j);
      return 0;
    }
    samples[j].resize(2 * (size_t)np);
    for (int k = 0; k < 2 * np; ++k) {
      if (!(std::cin >> samples[j][k])) {
        fprintf(stderr, "ERROR: failed to read coordinates of class %d\n", j);
        return 0;
      }
    }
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
  std::vector<uchar4> data;
  try {
    data.resize(n);
  } catch (...) {
    fprintf(stderr, "ERROR: not enough host memory\n");
    fclose(fin);
    return 0;
  }
  if (fread(data.data(), sizeof(uchar4), n, fin) != n) {
    fprintf(stderr, "ERROR: unexpected end of input file\n");
    fclose(fin);
    return 0;
  }
  fclose(fin);

  // Оценка вектора средних и ковариационной матрицы, обращение матрицы.
  double h_avg[MAX_CLASSES][3] = {};
  double h_inv[MAX_CLASSES][9] = {};
  double h_logdet[MAX_CLASSES] = {};
  for (int j = 0; j < nc; ++j) {
    size_t np = samples[j].size() / 2;
    std::vector<double> px(3 * np);
    double avg[3] = {0, 0, 0};
    for (size_t i = 0; i < np; ++i) {
      int x = samples[j][2 * i], y = samples[j][2 * i + 1];
      if (x < 0 || x >= w || y < 0 || y >= h) {
        fprintf(stderr, "ERROR: sample pixel (%d, %d) is out of image\n", x, y);
        return 0;
      }
      uchar4 p = data[(size_t)y * w + x];
      px[3 * i] = p.x;
      px[3 * i + 1] = p.y;
      px[3 * i + 2] = p.z;
      for (int c = 0; c < 3; ++c) avg[c] += px[3 * i + c];
    }
    for (int c = 0; c < 3; ++c) avg[c] /= (double)np;

    double cov[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (size_t i = 0; i < np; ++i) {
      double d[3];
      for (int c = 0; c < 3; ++c) d[c] = px[3 * i + c] - avg[c];
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) cov[3 * a + b] += d[a] * d[b];
    }
    if (np > 1)
      for (int k = 0; k < 9; ++k) cov[k] /= (double)(np - 1);

    // Обратная матрица через алгебраические дополнения.
    double a00 = cov[0], a01 = cov[1], a02 = cov[2];
    double a10 = cov[3], a11 = cov[4], a12 = cov[5];
    double a20 = cov[6], a21 = cov[7], a22 = cov[8];
    double c00 = a11 * a22 - a12 * a21;
    double c01 = a12 * a20 - a10 * a22;
    double c02 = a10 * a21 - a11 * a20;
    double det = a00 * c00 + a01 * c01 + a02 * c02;

    double *inv = h_inv[j];
    inv[0] = c00 / det;
    inv[1] = (a02 * a21 - a01 * a22) / det;
    inv[2] = (a01 * a12 - a02 * a11) / det;
    inv[3] = c01 / det;
    inv[4] = (a00 * a22 - a02 * a20) / det;
    inv[5] = (a02 * a10 - a00 * a12) / det;
    inv[6] = c02 / det;
    inv[7] = (a01 * a20 - a00 * a21) / det;
    inv[8] = (a00 * a11 - a01 * a10) / det;

    for (int c = 0; c < 3; ++c) h_avg[j][c] = avg[c];
    h_logdet[j] = log(fabs(det));
  }
  samples.clear();

  CSC(cudaMemcpyToSymbol(c_avg, h_avg, sizeof(h_avg)));
  CSC(cudaMemcpyToSymbol(c_inv, h_inv, sizeof(h_inv)));
  CSC(cudaMemcpyToSymbol(c_logdet, h_logdet, sizeof(h_logdet)));
  CSC(cudaMemcpyToSymbol(c_nc, &nc, sizeof(int)));

  uchar4 *d_data;
  CSC(cudaMalloc(&d_data, n * sizeof(uchar4)));
  CSC(cudaMemcpy(d_data, data.data(), n * sizeof(uchar4),
                 cudaMemcpyHostToDevice));

  classify<<<1024, 256>>>(d_data, n);
  CSC(cudaGetLastError());
  CSC(cudaDeviceSynchronize());

  CSC(cudaMemcpy(data.data(), d_data, n * sizeof(uchar4),
                 cudaMemcpyDeviceToHost));
  CSC(cudaFree(d_data));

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
