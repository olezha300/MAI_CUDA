#include "trace.hpp"
V recursive(const Scene &s, Path p, Count &rays) {
  auto b = stepRay(s, p, rays);
  V sum = b.color;
  for (int j = b.count - 1; j >= 0; j--)
    sum = sum + recursive(s, b.next[j], rays);
  return sum;
}
#include "geometry.hpp"
#include "math.hpp"
#include <cassert>
int main() {
  V x{1, 0, 0}, y{0, 1, 0}, z{0, 0, 1};
  assert(dot(x, y) == 0 && sq(cross(x, y) - z) == 0 && sq(unit({})) == 0);
  auto c = camera({}, y, 90, 4, 2);
  assert(dot(c.ray(0, 0).d, y) == 1 && c.ray(-1, 1).d.x < 0 && c.up.z == .5f);
  assert(sq(camera({}, z, 90, 1, 1).right) > .99f);
  Motion m{1, 2, 0, 1, 1, 1, 2, 1, 0, 0};
  assert(len(m.at(0) - m.at(2 * pi)) < 1e-5f);
  auto t = triangle({}, x, y);
  float distance = 3, u, v;
  assert(intersect({z * 2, z * (-1)}, t, 0, distance, u, v) && distance == 2);
  assert(intersect({z * (-1), z}, t, 0, distance, u, v) && distance == 1);
  assert(!intersect({z, x}, t, 0, distance, u, v) &&
         !intersect({z, z}, t, 0, distance, u, v));
  distance = 5;
  assert(!intersect({x + y + z, z * (-1)}, t, 0, distance, u, v));
  Scene s{};
  for (auto &b : s.body) {
    b.radius = 2;
    b.center = {1, 2, 3};
  }
  build(s);
  int nt[] = {8, 36, 20}, ne[] = {12, 30, 30}, nv[] = {6, 20, 12};
  for (int i = 0; i < 3; i++) {
    auto b = s.body[i];
    assert(b.end - b.first == nt[i] && b.stop - b.start == ne[i] &&
           int(vertices(i).size()) == nv[i]);
    for (int j = b.first; j < b.end; j++)
      assert(dot(s.tri[j].n, s.tri[j].a - b.center) > 0);
    for (int j = b.start; j < b.stop; j++) {
      assert(fabsf(len(s.edges[j].a - b.center) - 2) < 1e-5f);
      assert(fabsf(s.edges[j].length - s.edges[b.start].length) < 1e-5f);
    }
  }
  Pixel corners[] = {{255, 0, 0, 255},
                     {0, 255, 0, 255},
                     {0, 0, 255, 255},
                     {255, 255, 255, 255}};
  s.texture = {2, 2, corners};
  for (V a : {V{1, 1, 0}, V{2, 0, 0}}) {
    V b = {-a.y, a.x, 2};
    floorMesh(s, {}, a, a + b, b);
    for (int j : {64, 65}) {
      auto f = s.tri[j];
      V center = (a + b) * .5f;
      Hit h{};
      h.face = j;
      h.t = 10;
      assert(intersect({center + f.n, f.n * (-1)}, f, 0, h.t, h.u, h.v));
      assert(len(texel(s, h) - V{.5f, .5f, .5f}) < 1e-5f);
    }
  }
  assert(s.texture.sample(0, 0).x == 1 && s.texture.sample(1, 0).y == 1 &&
         s.texture.sample(0, 1).z == 1);
  Scene a{};
  a.eps = 1e-5f;
  a.body[0].end = 1;
  a.tri[0] = t;
  Ray shadow{{.2f, .2f, 1}, {0, 0, -1}};
  assert(visibility(a, shadow, .5f) == 1 && visibility(a, shadow, 2) == 0);
  a.body[0].mat.pass = .4f;
  assert(visibility(a, shadow, 2) == .4f);
  a.body[0].mat.mirror = .6f;
  a.body[1].first = 1;
  a.body[1].end = 2;
  a.tri[1] = triangle(z * (-1), x - z, y - z);
  a.body[1].mat = a.body[0].mat;
  for (int d : {0, 1, 2, 3, 5, 32}) {
    a.depth = d;
    Count l = 0, r = 0;
    V p = recursive(a, {shadow, 1, 0}, l), q = trace(a, shadow, r);
    assert(l == r && l == Count(1 + 2 * d) && len(p - q) < 1e-5f);
  }
  assert(sq(reflectRay(z, z) + z) == 0);
  a.width = a.height = 1;
  for (int n : {1, 2, 3, 4, 8, 16}) {
    a.n = n;
    Count rays = 0;
    renderPixel(a, camera(z, z * 2, 60, 1, 1), 0, rays);
    assert(rays == Count(n * n));
  }
  Edge e{{}, x, 1, .02f};
  for (int i = 0; i < 10; i++) {
    Hit h{2, 0, 0, -1, 0, {}};
    edgeHit({bulbCenter(e, i, 10) + z, z * (-1)}, e, 10, 1e-5f, 0, h);
    assert(h.face == -2);
  }
}
