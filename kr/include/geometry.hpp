#pragma once
#include "scene.hpp"
#include <algorithm>
#include <set>
#include <utility>
#include <vector>
inline std::vector<V> vertices(int id) {
  std::vector<V> p;
  float g = (1 + sqrtf(5)) / 2;
  for (float i : {-1.f, 1.f}) {
    if (id == 0) {
      p.insert(p.end(), {{i, 0, 0}, {0, i, 0}, {0, 0, i}});
      continue;
    }
    for (float j : {-1.f, 1.f}) {
      if (id == 1)
        for (float k : {-1.f, 1.f})
          p.push_back({i, j, k});
      float a = id == 1 ? i / g : i, b = j * g;
      p.insert(p.end(), {{0, a, b}, {a, b, 0}, {b, 0, a}});
    }
  }
  for (auto &v : p)
    v = unit(v);
  return p;
}
// Supporting planes identify faces before fan triangulation.
inline void build(Scene &s) {
  int nt = 0, ne = 0;
  for (int id = 0; id < 3; ++id) {
    auto &b = s.body[id];
    b.first = nt;
    b.start = ne;
    auto p = vertices(id);
    int n = int(p.size());
    std::set<std::vector<int>> faces;
    for (int i = 0; i < n; i++)
      for (int j = i + 1; j < n; j++)
        for (int k = j + 1; k < n; k++) {
          V normal = unit(cross(p[j] - p[i], p[k] - p[i]));
          if (dot(normal, p[i]) < 0)
            normal = normal * (-1);
          std::vector<int> face;
          for (int m = 0; m < n; m++) {
            float d = dot(normal, p[m] - p[i]);
            if (d > 1e-5f) {
              face.clear();
              break;
            }
            if (fabsf(d) < 1e-5f)
              face.push_back(m);
          }
          if (!face.empty())
            faces.insert(face);
        }
    int adjacent[20][20] = {};
    auto world = [&](int i) { return b.center + p[i] * b.radius; };
    for (auto f : faces) {
      V center{};
      for (int i : f)
        center = center + p[i];
      center = center * (1.f / f.size());
      V x = unit(p[f[0]] - center), y = cross(unit(center), x);
      auto angle = [&](int i) { return atan2f(dot(p[i], y), dot(p[i], x)); };
      std::sort(f.begin(), f.end(),
                [&](int i, int j) { return angle(i) < angle(j); });
      for (size_t j = 0; j < f.size(); j++) {
        int a = f[j], c = f[(j + 1) % f.size()];
        if (a > c)
          std::swap(a, c);
        if (++adjacent[a][c] == 1) {
          V d = world(c) - world(a);
          require(ne < 72 && len(d) > 0, "invalid edge");
          s.edges[ne++] = {
              world(a), unit(d), len(d),
              fminf(.026f * b.radius, .32f * len(d) / (b.lamps + 1.f))};
        }
      }
      for (size_t j = 2; j < f.size(); j++) {
        require(nt < 64, "invalid face count");
        s.tri[nt++] = triangle(world(f[0]), world(f[j - 1]), world(f[j]));
      }
    }
    for (auto &row : adjacent)
      for (int count : row)
        require(!count || count == 2, "open surface");
    b.end = nt;
    b.stop = ne;
    require(n - (ne - b.start) + int(faces.size()) == 2, "Euler check failed");
  }
  require(nt == 64 && ne == 72, "invalid geometry");
  s.body[3].first = 64;
  s.body[3].end = 66;
}
inline void floorMesh(Scene &s, V a, V b, V c, V d) {
  V x = b - a, y = d - a;
  require(len(c - b - y) < 1e-4f * (len(x) + len(y)) &&
              fabsf(dot(x, y)) < 1e-4f * len(x) * len(y),
          "floor must be rectangular");
  s.tri[64] = triangle(a, b, c);
  s.tri[65] = triangle(a, c, d);
}
