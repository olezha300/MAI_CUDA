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

#include <chrono>
#include <algorithm>
#include <random>
int main(){
 std::mt19937 rng(7);
 std::vector<uchar4> p(PART_SIZE);
 for(auto &x:p) x={(unsigned char)rng(),(unsigned char)rng(),(unsigned char)rng(),0};
 ClassData h[16]={};
 for(auto &c:h){
  for(int j=0;j<3;j++){
   float m=rng()%256;
   c.a[j==0?0:j==1?3:5]=1.f/400;
   c.b[j]=2*m/400;
   c.c-=m*m/400;
  }
 }

#define CHECK(x) if(!checkCuda(x)) return 1
 cudaDeviceProp prop{};
 CHECK(cudaGetDeviceProperties(&prop,0));
 printf("%s CC %d.%d SM %d global %zu shared/block %zu const %zu regs/block %d threads/block %d grid %d %d %d block %d %d %d\n",prop.name,prop.major,prop.minor,prop.multiProcessorCount,prop.totalGlobalMem,prop.sharedMemPerBlock,prop.totalConstMem,prop.regsPerBlock,prop.maxThreadsPerBlock,prop.maxGridSize[0],prop.maxGridSize[1],prop.maxGridSize[2],prop.maxThreadsDim[0],prop.maxThreadsDim[1],prop.maxThreadsDim[2]);
 CHECK(cudaMemcpyToSymbol(classes,h,sizeof(h)));
 uchar4 *dev=nullptr;
 CHECK(cudaMalloc(&dev,p.size()*sizeof(uchar4)));
 CHECK(cudaMemcpy(dev,p.data(),p.size()*sizeof(uchar4),cudaMemcpyHostToDevice));
 cudaEvent_t start,end;
 CHECK(cudaEventCreate(&start));
 CHECK(cudaEventCreate(&end));
 int grids[]={1,64,256,1024}, threads[]={32,128,256,1024};
 puts("pixels blocks threads median_ms");
 for(int k=0;k<4;k++){
  classify<<<grids[k],threads[k]>>>(dev,p.size(),16);
  CHECK(cudaDeviceSynchronize());
  for(size_t n:{10000,1000000,16000000,400000000}){
   float ms[3];
   for(auto &v:ms){
    CHECK(cudaEventRecord(start));
    for(size_t j=0;j<n;j+=PART_SIZE){
     classify<<<grids[k],threads[k]>>>(dev,std::min(n-j,PART_SIZE),16);
    }
    CHECK(cudaEventRecord(end));
    CHECK(cudaEventSynchronize(end));
    CHECK(cudaEventElapsedTime(&v,start,end));
   }
   std::sort(ms,ms+3);
   printf("%zu %d %d %.6f\n",n,grids[k],threads[k],ms[1]); fflush(stdout);
  }
 }
 CHECK(cudaFree(dev));
}
