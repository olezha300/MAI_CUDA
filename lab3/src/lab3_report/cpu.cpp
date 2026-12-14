#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
struct uchar4 { unsigned char x,y,z,w; };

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

 ClassData classes[MAX_CLASSES];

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

 void classify(uchar4 *pixels, size_t n, int nc) {
  size_t id = 0;
  size_t step = 1;

  for (size_t i = id; i < n; i += step) {
    uchar4 p = pixels[i];
    float r = p.x, g = p.y, b = p.z;
    float best = -INFINITY;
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
 memcpy(classes,h,sizeof(h));
 volatile unsigned checksum=0;
 classify(p.data(),p.size(),16);
 for(size_t n:{10000,1000000,16000000,400000000}){
  double times[3];
  for(auto &ms:times){
   auto start=std::chrono::steady_clock::now();
   for(size_t j=0;j<n;j+=PART_SIZE){
    size_t count=std::min(n-j,PART_SIZE);
    classify(p.data(),count,16);
    asm volatile("" : : "r"(p.data()) : "memory");
    checksum+=p[count-1].w;
   }
   ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  }
  std::sort(times,times+3);
  printf("%zu %.6f %.6f %.6f\n",n,times[0],times[1],times[2]); fflush(stdout);
 }
}
