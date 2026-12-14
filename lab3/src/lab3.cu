#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <vector>

const int MAX_CLASSES = 32;
const int BLOCKS = 256;
const int THREADS = 256;
const size_t PART_SIZE = 1024 * 1024;

struct ClassData {
  float a[6];
  float b[3];
  float c;
};

__constant__ ClassData classes[MAX_CLASSES];

bool checkCuda(cudaError_t err) {
  if (err != cudaSuccess) {
    fprintf(stderr, "ERROR: CUDA: %s\n", cudaGetErrorString(err));
    return false;
  }
  return true;
}

bool inverseMatrix(double a[3][3], double inv[3][3], double &det) {
  double m[3][6] = {};
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      m[i][j] = a[i][j];
    }
    m[i][i + 3] = 1.0;
  }

  det = 1.0;
  for (int i = 0; i < 3; i++) {
    int k = i;
    for (int j = i + 1; j < 3; j++) {
      if (fabs(m[j][i]) > fabs(m[k][i])) {
        k = j;
      }
    }
    if (fabs(m[k][i]) < 1e-12 || !std::isfinite(m[k][i])) {
      return false;
    }
    if (k != i) {
      for (int j = 0; j < 6; j++) {
        double t = m[i][j];
        m[i][j] = m[k][j];
        m[k][j] = t;
      }
      det = -det;
    }
    double v = m[i][i];
    det *= v;
    for (int j = 0; j < 6; j++) {
      m[i][j] /= v;
    }
    for (int j = 0; j < 3; j++) {
      if (j == i) {
        continue;
      }
      double t = m[j][i];
      for (int q = 0; q < 6; q++) {
        m[j][q] -= t * m[i][q];
      }
    }
  }
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      inv[i][j] = m[i][j + 3];
    }
  }
  return std::isfinite(det) && det != 0.0;
}

__global__ void classify(uchar4 *pixels, size_t n, int nc) {
  size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t step = (size_t)gridDim.x * blockDim.x;

  for (size_t i = id; i < n; i += step) {
    uchar4 p = pixels[i];
    float r = p.x, g = p.y, b = p.z;
    float best = -CUDART_INF_F;
    int answer = 0;

    for (int j = 0; j < nc; j++) {
      ClassData cl = classes[j];
      float d = cl.a[0] * r * r + 2 * cl.a[1] * r * g + 2 * cl.a[2] * r * b +
                cl.a[3] * g * g + 2 * cl.a[4] * g * b + cl.a[5] * b * b;
      float value = -d + cl.b[0] * r + cl.b[1] * g + cl.b[2] * b + cl.c;
      if (value > best) {
        best = value;
        answer = j;
      }
    }
    p.w = (unsigned char)answer;
    pixels[i] = p;
  }
}

int solve() {
  char input[4096], output[4096];
  if (scanf("%4095s %4095s", input, output) != 2) {
    fprintf(stderr, "ERROR: wrong file names\n");
    return 0;
  }
  if (strcmp(input, output) == 0) {
    fprintf(stderr, "ERROR: file names must be different\n");
    return 0;
  }

  FILE *f = fopen(input, "rb");
  if (!f) {
    fprintf(stderr, "ERROR: cannot open input file\n");
    return 0;
  }

  int32_t w, h;
  if (fread(&w, 4, 1, f) != 1 || fread(&h, 4, 1, f) != 1 || w <= 0 || h <= 0 ||
      (uint64_t)w * h > 400000000ULL) {
    fprintf(stderr, "ERROR: wrong image size\n");
    fclose(f);
    return 0;
  }
  size_t n = (size_t)w * h;
  std::vector<uchar4> pixels(n);
  if (fread(pixels.data(), sizeof(uchar4), n, f) != n) {
    fprintf(stderr, "ERROR: cannot read image\n");
    fclose(f);
    return 0;
  }
  fclose(f);

  int nc;
  if (scanf("%d", &nc) != 1 || nc < 1 || nc > MAX_CLASSES) {
    fprintf(stderr, "ERROR: wrong number of classes\n");
    return 0;
  }

  ClassData hostClasses[MAX_CLASSES] = {};
  for (int j = 0; j < nc; j++) {
    int np;
    if (scanf("%d", &np) != 1 || np < 2 || np > (1 << 19)) {
      fprintf(stderr, "ERROR: wrong sample size\n");
      return 0;
    }

    double avg[3] = {};
    double sum[3][3] = {};
    for (int i = 0; i < np; i++) {
      int x, y;
      if (scanf("%d %d", &x, &y) != 2 || x < 0 || x >= w || y < 0 || y >= h) {
        fprintf(stderr, "ERROR: wrong pixel coordinates\n");
        return 0;
      }
      uchar4 p = pixels[(size_t)y * w + x];
      double rgb[3] = {(double)p.x, (double)p.y, (double)p.z};

      // Считаем среднее и сумму для ковариации.
      double diff[3], diff2[3];
      for (int a = 0; a < 3; a++) {
        diff[a] = rgb[a] - avg[a];
        avg[a] += diff[a] / (i + 1);
        diff2[a] = rgb[a] - avg[a];
      }
      for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
          sum[a][b] += diff[a] * diff2[b];
        }
      }
    }

    double cov[3][3], inv[3][3], det;
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b < 3; b++) {
        cov[a][b] = sum[a][b] / (np - 1);
      }
    }
    if (!inverseMatrix(cov, inv, det)) {
      fprintf(stderr, "ERROR: covariance matrix cannot be inverted\n");
      return 0;
    }

    for (int a = 0; a < 3; a++) {
      for (int b = a + 1; b < 3; b++) {
        inv[a][b] = inv[b][a] = (inv[a][b] + inv[b][a]) / 2;
      }
    }

    double v[3] = {};
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b < 3; b++) {
        v[a] += 2 * inv[a][b] * avg[b];
      }
    }

    double c = -log(fabs(det));
    for (int a = 0; a < 3; a++) {
      c -= avg[a] * v[a] / 2;
    }

    hostClasses[j].a[0] = (float)inv[0][0];
    hostClasses[j].a[1] = (float)inv[0][1];
    hostClasses[j].a[2] = (float)inv[0][2];
    hostClasses[j].a[3] = (float)inv[1][1];
    hostClasses[j].a[4] = (float)inv[1][2];
    hostClasses[j].a[5] = (float)inv[2][2];
    for (int a = 0; a < 3; a++) {
      hostClasses[j].b[a] = (float)v[a];
    }
    hostClasses[j].c = (float)c;
  }

  if (!checkCuda(
          cudaMemcpyToSymbol(classes, hostClasses, sizeof(hostClasses)))) {
    return 0;
  }

  uchar4 *gpu = nullptr;
  size_t part = n < PART_SIZE ? n : PART_SIZE;
  if (!checkCuda(cudaMalloc((void **)&gpu, part * sizeof(uchar4)))) {
    return 0;
  }

  bool ok = true;
  for (size_t i = 0; i < n; i += part) {
    size_t count = n - i < part ? n - i : part;
    if (!checkCuda(cudaMemcpy(gpu, pixels.data() + i, count * sizeof(uchar4),
                              cudaMemcpyHostToDevice))) {
      ok = false;
      break;
    }
    classify<<<BLOCKS, THREADS>>>(gpu, count, nc);
    if (!checkCuda(cudaGetLastError()) ||
        !checkCuda(cudaMemcpy(pixels.data() + i, gpu, count * sizeof(uchar4),
                              cudaMemcpyDeviceToHost))) {
      ok = false;
      break;
    }
  }
  cudaFree(gpu);
  if (!ok) {
    return 0;
  }

  f = fopen(output, "wb");
  if (!f) {
    fprintf(stderr, "ERROR: cannot open output file\n");
    return 0;
  }
  bool written = fwrite(&w, 4, 1, f) == 1 && fwrite(&h, 4, 1, f) == 1 &&
                 fwrite(pixels.data(), sizeof(uchar4), n, f) == n;
  if (fclose(f) != 0) {
    written = false;
  }
  if (!written) {
    fprintf(stderr, "ERROR: cannot write image\n");
  }
  return 0;
}

int main() {
  try {
    return solve();
  } catch (...) {
    fprintf(stderr, "ERROR: not enough memory or another error\n");
    return 0;
  }
}
