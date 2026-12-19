#pragma once
#include "math.hpp"
struct Pixel {
  unsigned char r, g, b, a;
};
struct Texture {
  int w, h;
  const Pixel *data;
  HD V get(int i, int j) const {
    auto p = data[j * w + i];
    return V{float(p.r), float(p.g), float(p.b)} * (1.f / 255);
  }
  HD V sample(float u, float v) const {
    float x = clamp01(u) * (w - 1), y = clamp01(v) * (h - 1);
    int i = int(x), j = int(y), k = i + 1 < w ? i + 1 : i,
        l = j + 1 < h ? j + 1 : j;
    float a = x - i, b = y - j;
    return (get(i, j) * (1 - a) + get(k, j) * a) * (1 - b) +
           (get(i, l) * (1 - a) + get(k, l) * a) * b;
  }
};
struct Material {
  V color;
  float mirror, pass;
};
struct Body {
  V center;
  Material mat;
  float radius;
  int lamps, first, end, start, stop;
};
struct Edge {
  V a, axis;
  float length, bulb;
};
struct Light {
  V pos, color;
};
struct Scene {
  Body body[4];
  Triangle tri[66];
  Edge edges[72];
  Light light[4];
  int lights, width, height, depth, n;
  float eps;
  bool bounds;
  Texture texture;
};
