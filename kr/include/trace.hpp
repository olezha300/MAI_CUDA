#pragma once
#include "scene.hpp"
using Count = unsigned long long;
struct Hit {
  float t, u, v;
  int id, face;
  V normal;
};
HD bool possible(Ray r, const Body &b, float limit) {
  V delta = b.center - r.o;
  float t = fmaxf(0, fminf(limit, dot(delta, r.d)));
  return sq(delta - r.d * t) <= 1.07f * b.radius * b.radius;
}
HD V bulbCenter(const Edge &e, int i, int count) {
  return e.a + e.axis * (e.length * (i + 1) / (count + 1.f));
}
// Finite cylinder and a row of spheres. Reject distant lines first.
HD void edgeHit(Ray r, const Edge &e, int m, float eps, int id, Hit &h) {
  V q = r.o - e.a;
  float x = dot(q, e.axis), y = dot(r.d, e.axis);
  V p = q - e.axis * x, d = r.d - e.axis * y;
  float a = sq(d), b = dot(p, d), c = sq(p);
  if (a > 1e-10f) {
    if (a * (c - e.bulb * e.bulb) > b * b + 1e-6f * a)
      return;
    float disc = b * b - a * (c - .075f * e.bulb * e.bulb);
    if (disc >= 0) {
      float t = (-b - sqrtf(disc)) / a, z = x + t * y;
      if (t > eps && t < h.t && z >= 0 && z <= e.length)
        h = {t, 0, 0, id, -1, unit(p + d * t)};
    }
  }
  for (int i = 0; i < m; i++) {
    V v = bulbCenter(e, i, m) - r.o;
    float l = dot(v, r.d), z = e.bulb * e.bulb - sq(v - r.d * l);
    if (z < 0)
      continue;
    float t = l - sqrtf(z);
    if (t > eps && t < h.t)
      h = {t, 0, 0, id, -2, {}};
  }
}
HD Hit closest(const Scene &s, Ray r, float limit) {
  Hit h{limit, 0, 0, -1, 0, {}};
  for (int i = 0; i < 4; i++) {
    const Body &b = s.body[i];
    if (i < 3 && s.bounds && !possible(r, b, h.t))
      continue;
    for (int k = b.first; k < b.end; k++) {
      const auto &f = s.tri[k];
      if (intersect(r, f, s.eps, h.t, h.u, h.v)) {
        h.id = i;
        h.face = k;
        h.normal = f.n;
      }
    }
    for (int k = b.start; k < b.stop; k++)
      edgeHit(r, s.edges[k], b.lamps, s.eps, i, h);
  }
  return h;
}
HD V texel(const Scene &s, Hit h) {
  return h.face == 64 ? s.texture.sample(h.u + h.v, h.v)
                      : s.texture.sample(h.u, h.u + h.v);
}
HD float visibility(const Scene &s, Ray r, float dist) {
  float k = 1;
  // At most two crossings per convex body plus the floor.
  for (int i = 0; i < 8; i++) {
    Hit h = closest(s, r, dist);
    if (h.id < 0)
      return k;
    if (h.face < 0)
      return 0;
    k *= s.body[h.id].mat.pass;
    if (k == 0)
      return 0;
    float t = h.t + 2 * s.eps;
    dist -= t;
    r.o = r.o + r.d * t;
  }
  return 0;
}
HD V emission(V color) { return V{.9f, .9f, .9f} + color * 5; }
HD V lighting(const Scene &s, V p, V normal, V reflected, V base, Count &rays) {
  V color = base * .12f;
  for (int i = 0; i < s.lights; i++) {
    V v = s.light[i].pos - p;
    float distance = len(v);
    if (distance <= s.eps)
      continue;
    V l = v * (1 / distance);
    float cosine = dot(l, normal);
    if (cosine <= 0)
      continue;
    ++rays;
    float k = visibility(s, {p + normal * s.eps, l}, distance - s.eps);
    float spec = .65f * powf(clamp01(dot(l, reflected)), 48);
    color =
        color + (base * cosine + V{spec, spec, spec}) * s.light[i].color * k;
  }
  // Local diffuse glow with finite support. Only nearby edges can contribute.
  for (int i = 0; i < 3; i++) {
    const Body &b = s.body[i];
    if (!b.lamps || sq(p - b.center) > 1.7f * b.radius * b.radius)
      continue;
    for (int j = b.start; j < b.stop; j++) {
      const Edge &e = s.edges[j];
      float t = clamp01(dot(p - e.a, e.axis) / e.length);
      float range = 10 * e.bulb;
      if (sq(p - e.a - e.axis * (t * e.length)) >= range * range)
        continue;
      for (int k = 0; k < b.lamps; k++) {
        V v = bulbCenter(e, k, b.lamps) - p;
        float d = len(v);
        if (d >= range || d <= e.bulb)
          continue;
        V l = v * (1 / d);
        float cosine = dot(normal, l);
        if (cosine <= 0)
          continue;
        ++rays;
        float f = (1 - d / range) * e.bulb / d;
        color = color + emission(b.mat.color) * base *
                            (cosine * f * f *
                             visibility(s, {p + normal * s.eps, l},
                                        d - e.bulb - 2 * s.eps));
      }
    }
  }
  return color;
}
constexpr int maxDepth = 32;
struct Path {
  Ray ray;
  float weight;
  int depth;
};
struct Branches {
  Path next[2];
  int count;
  V color;
};
HD Branches stepRay(const Scene &s, Path path, Count &rays) {
  ++rays;
  Ray r = path.ray;
  Hit h = closest(s, r, 1e30f);
  Branches out{};
  if (h.id < 0) {
    float a = clamp01(.5f + .5f * r.d.z);
    out.color =
        (V{.008f, .013f, .033f} + V{.05f, .085f, .15f} * (a * a)) * path.weight;
    return out;
  }
  Material m = s.body[h.id].mat;
  if (h.face == -2) {
    out.color = emission(m.color) * path.weight;
    return out;
  }
  if (h.face == -1)
    m = {{.09f, .12f, .18f}, .35f, 0};
  if (h.id == 3)
    m.color = m.color * texel(s, h);
  V p = r.o + r.d * h.t,
    n = dot(h.normal, r.d) > 0 ? h.normal * (-1) : h.normal;
  V refl = unit(reflectRay(r.d, n));
  float local = fmaxf(0, 1 - m.mirror - m.pass);
  if (local > 0)
    out.color = lighting(s, p, n, refl, m.color, rays) * (local * path.weight);
  if (path.depth < s.depth) {
    if (m.mirror > 0)
      out.next[out.count++] = {
          {p + n * s.eps, refl}, path.weight * m.mirror, path.depth + 1};
    if (m.pass > 0)
      out.next[out.count++] = {
          {p - n * s.eps, r.d}, path.weight * m.pass, path.depth + 1};
  }
  return out;
}
HD V trace(const Scene &s, Ray r, Count &rays) {
  Path stack[maxDepth + 1];
  int size = 1;
  stack[0] = {r, 1, 0};
  V sum{};
  while (size) {
    Branches b = stepRay(s, stack[--size], rays);
    sum = sum + b.color;
    // At most one deferred sibling per level. Depth checked on input.
    for (int i = 0; i < b.count; i++)
      stack[size++] = b.next[i];
  }
  return sum;
}
HD unsigned char channel(float f) {
  return (unsigned char)(255 * sqrtf(clamp01(f)) + .5f);
}
HD Pixel renderPixel(const Scene &s, Camera cam, int index, Count &rays) {
  V sum{};
  int x = index % s.width, y = index / s.width;
  for (int j = 0; j < s.n; j++)
    for (int i = 0; i < s.n; i++) {
      Ray r = cam.ray(2 * (x + (i + .5f) / s.n) / s.width - 1,
                      1 - 2 * (y + (j + .5f) / s.n) / s.height);
      sum = sum + trace(s, r, rays);
    }
  sum = sum * (1.f / (s.n * s.n));
  return {channel(sum.x), channel(sum.y), channel(sum.z), 255};
}
