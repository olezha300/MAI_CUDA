#pragma once
#include <cmath>
#include <stdexcept>
#ifdef __CUDACC__
#define HD __host__ __device__ inline
#else
#define HD inline
#endif
constexpr float pi = 3.14159265358979323846f;
struct V {
  float x, y, z;
};
HD V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
HD V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
HD V operator*(V a, float b) { return {a.x * b, a.y * b, a.z * b}; }
HD V operator*(V a, V b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
HD float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
HD V cross(V a, V b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
HD float sq(V a) { return dot(a, a); }
HD float len(V a) { return sqrtf(sq(a)); }
HD V unit(V a) {
  float l = len(a);
  return l > 0 ? a * (1 / l) : V{};
}
HD float clamp01(float x) { return fminf(1, fmaxf(0, x)); }
HD V reflectRay(V d, V n) { return d - n * (2 * dot(d, n)); }
struct Ray {
  V o, d;
};
struct Triangle {
  V a, e, f, n;
};
inline void require(bool b, const char *msg) {
  if (!b)
    throw std::runtime_error(msg);
}
inline Triangle triangle(V a, V b, V c) {
  V n = unit(cross(b - a, c - a));
  require(sq(n) > .99f, "degenerate triangle");
  return {a, b - a, c - a, n};
}
HD bool intersect(Ray r, const Triangle &t, float eps, float &best, float &u,
                  float &v) {
  V p = cross(r.d, t.f);
  float det = dot(t.e, p);
  if (fabsf(det) < 1e-12f)
    return false;
  V s = r.o - t.a;
  float x = dot(s, p) / det;
  if (x < -1e-6f || x > 1.000001f)
    return false;
  V q = cross(s, t.e);
  float y = dot(r.d, q) / det;
  if (y < -1e-6f || x + y > 1.000001f)
    return false;
  float z = dot(t.f, q) / det;
  if (z <= eps || z >= best)
    return false;
  best = z;
  u = x;
  v = y;
  return true;
}
struct Motion {
  float r, z, phi, ar, az, wr, wz, wp, pr, pz;
  V at(float t) const {
    float radius = r + ar * sinf(wr * t + pr), a = phi + wp * t;
    return {radius * cosf(a), radius * sinf(a), z + az * sinf(wz * t + pz)};
  }
};
struct Camera {
  V eye, forward, right, up;
  HD Ray ray(float x, float y) const {
    return {eye, unit(forward + right * x + up * y)};
  }
};
inline Camera camera(V a, V b, float fov, int w, int h) {
  V d = unit(b - a);
  require(sq(d) > .99f, "invalid view");
  V x = unit(cross(d, fabsf(d.z) > .999999f ? V{0, 1, 0} : V{0, 0, 1}));
  float s = tanf(fov * pi / 360);
  return {a, d, x * s, cross(x, d) * (s * h / w)};
}
