#include "default.hpp"
#include "geometry.hpp"
#include "trace.hpp"
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
using namespace std;
using Clock = chrono::steady_clock;
double elapsed(Clock::time_point start) {
  return chrono::duration<double, milli>(Clock::now() - start).count();
}
template <class T> T readValue() {
  T a{};
  require(bool(cin >> a), "invalid or missing field");
  return a;
}
float number() {
  float x = readValue<float>();
  require(isfinite(x) && fabsf(x) <= 1e7f, "numeric range");
  return x;
}
V vec() { return {number(), number(), number()}; }
float factor() {
  float x = number();
  require(x >= 0 && x <= 1, "expected value in [0,1]");
  return x;
}
V rgb() { return {factor(), factor(), factor()}; }
Motion motion() {
  return {number(), number(), number(), number(), number(),
          number(), number(), number(), number(), number()};
}
string expandHome(string path) {
  if (path.substr(0, 2) == "~/") {
    auto home = getenv("HOME");
    require(home, "HOME unavailable");
    return string(home) + path.substr(1);
  }
  return path;
}
int pixels(int w, int h) {
  require(w > 0 && h > 0 && 1LL * w * h <= 134217728 && w <= 8388608 &&
              h <= 8388608,
          "image too large or invalid");
  return w * h;
}
Texture loadTexture(string name, vector<Pixel> &data) {
  static_assert(sizeof(int) == 4 && sizeof(Pixel) == 4, "unsupported platform");
  ifstream f(expandHome(name), ios::binary | ios::ate);
  auto size = f.tellg();
  int dim[2];
  require(size >= 8 && f.seekg(0).read((char *)dim, 8), "cannot read texture");
  int count = pixels(dim[0], dim[1]);
  require(size == 8 + 4LL * count, "invalid texture size");
  data.resize(count);
  require(bool(f.read((char *)data.data(), 4LL * count)),
          "texture read failed");
  return {dim[0], dim[1], data.data()};
}
void save(const string &path, int w, int h, const vector<Pixel> &data) {
  ofstream out(path, ios::binary);
  int dim[] = {w, h};
  out.write((char *)dim, 8).write((const char *)data.data(), data.size() * 4);
  out.close();
  require(bool(out), "image write failed");
}
struct Config {
  Scene s{};
  int frames;
  string pattern;
  float fov;
  Motion eye, target;
  vector<Pixel> tex;
  void parse() {
    frames = readValue<int>();
    require(frames > 0, "invalid frame count");
    pattern = expandHome(readValue<string>());
    size_t pos = pattern.find('%');
    require(pos != string::npos && pattern.substr(pos, 2) == "%d" &&
                pattern.find('%', pos + 1) == string::npos,
            "expected one %d");
    s.width = readValue<int>();
    s.height = readValue<int>();
    int count = pixels(s.width, s.height);
    fov = number();
    require(fov > 0 && fov < 180, "invalid FOV");
    eye = motion();
    target = motion();
    s.bounds = true;
    float scale = 0;
    Count lamps = 0;
    for (int i = 0; i < 3; i++) {
      auto &b = s.body[i];
      b.center = vec();
      b.mat.color = rgb();
      b.radius = number();
      require(b.radius > 0, "invalid radius");
      scale = max(scale, b.radius);
      b.mat.mirror = factor();
      b.mat.pass = factor();
      require(b.mat.mirror + b.mat.pass <= 1, "material weights exceed one");
      b.lamps = readValue<int>();
      require(b.lamps >= 0 && b.lamps <= 100000, "invalid lamp count");
      lamps += b.lamps * (i ? 30 : 12);
    }
    s.eps = scale * 2e-5f;
    V a = vec(), b = vec(), c = vec(), d = vec();
    floorMesh(s, a, b, c, d);
    string file = readValue<string>();
    s.body[3].mat = {rgb(), factor(), 0};
    s.lights = readValue<int>();
    require(s.lights >= 0 && s.lights <= 4, "invalid lights");
    for (int i = 0; i < s.lights; i++)
      s.light[i] = {vec(), rgb()};
    s.depth = readValue<int>();
    s.n = readValue<int>();
    require(s.depth >= 0 && s.depth <= maxDepth && s.n > 0 && s.n <= 4096,
            "depth or SSAA out of range");
    require(Count(count) * s.n * s.n <= numeric_limits<Count>::max() /
                                            ((1ULL << (s.depth + 1)) - 1) /
                                            (1 + s.lights + lamps),
            "possible ray counter overflow");
    string extra;
    require(!(cin >> extra), "trailing fields");
    build(s);
    s.texture = loadTexture(file, tex);
  }
};
#ifndef __CUDACC__
struct Device {
  float kernelMs = 0;
  void init(const Scene &) {
    throw runtime_error("CUDA unavailable in CPU build");
  }
  Count render(Camera, Pixel *) { return 0; }
};
#endif
int main(int argc, char **argv) {
  try {
    string mode = argc > 1 ? argv[1] : "--gpu";
    require(argc <= 2, "too many arguments");
    if (mode == "--default") {
      cout << preset;
      return 0;
    }
    require(mode == "--gpu" || mode == "--cpu", "unknown mode");
    Config cfg;
    cfg.parse();
    Scene &s = cfg.s;
#ifdef BENCH
    if (getenv("BRUTE"))
      s.bounds = false;
#endif
    vector<Pixel> image(s.width * s.height);
    Device dev;
    if (mode == "--gpu")
      dev.init(s);
    for (int i = 0; i < cfg.frames; i++) {
      auto start = Clock::now();
      float t = 2 * pi * (float(i) / cfg.frames);
      Camera cam =
          camera(cfg.eye.at(t), cfg.target.at(t), cfg.fov, s.width, s.height);
      Count rays = 0;
      auto loopStart = Clock::now();
      if (mode == "--cpu") {
        for (int k = 0; k < s.width * s.height; k++)
          image[k] = renderPixel(s, cam, k, rays);
      } else
        rays = dev.render(cam, image.data());
      double loop = elapsed(loopStart), ms = elapsed(start);
      string path = cfg.pattern;
      path.replace(path.find('%'), 2, to_string(i));
      auto io = Clock::now();
      save(path, s.width, s.height, image);
#ifdef BENCH
      cerr << "PROFILE " << setprecision(10) << loop << " " << elapsed(io)
           << " " << dev.kernelMs << "\n";
#else
      (void)io;
      (void)loop;
#endif
      cout << i << '\t' << fixed << setprecision(6) << ms << '\t' << rays
           << endl;
      require(bool(cout), "stdout error");
    }
  } catch (const exception &e) {
    cerr << "ERROR: " << e.what() << endl;
  }
  return 0;
}
