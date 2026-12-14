#ifdef __APPLE__
#define GL_SILENCE_DEPRECATION
#include <GLUT/glut.h>
#include <OpenGL/gl.h>
#include <OpenGL/glu.h>
#else
#include <GL/glew.h>

#include <GL/freeglut.h>
#include <GL/glu.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

constexpr int count = 150;
constexpr int resolution = 160;
constexpr float pi = 3.14159265f;
constexpr float a = 15.f;
constexpr float radius = 0.38f;
constexpr float dt = 0.01f;
constexpr float damping = 0.99f;
constexpr float gravity = 20.f;
constexpr float k = 50.f;
constexpr float epsilon = 0.001f;
constexpr float particleCharge = 1.f;
constexpr float cameraCharge = 30.f;
constexpr float shotCharge = 50.f;
constexpr float shotSpeed = 10.f;
constexpr float shiftZ = 0.75f;

struct Vec {
  float x, y, z;
  Vec operator+(Vec b) const { return {x + b.x, y + b.y, z + b.z}; }
  Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
  Vec operator*(float s) const { return {x * s, y * s, z * s}; }
  float squared() const { return x * x + y * y + z * z; }
};

struct Body {
  Vec position, velocity;
};

struct Camera {
  Vec position = {34.f, -42.f, 36.f};
  float yaw = std::atan2(42.f, -34.f);
  float pitch = -0.39f;

  Vec direction() const {
    return {std::cos(yaw) * std::cos(pitch), std::sin(yaw) * std::cos(pitch),
            std::sin(pitch)};
  }
};

struct Pixel {
  GLubyte r, g, b;
};

using Particles = std::array<Body, count>;
Particles particles, nextParticles;
Camera camera;
Body shot{};
bool activeShot = false;
std::array<Pixel, resolution * resolution> field;
GLuint floorTexture, sphereTexture, vertexBuffer, indexBuffer;
GLsizei indexCount;
int width = 1100, height = 800;
bool keys[256]{};
bool arrows[GLUT_KEY_DOWN + 1]{};
int pressedButton = -1;
bool dragging = false;
int lastX, lastY;

void reset() {
  std::mt19937 random(6);
  std::uniform_real_distribution<float> coordinate(-a + radius, a - radius);
  for (auto &body : particles) {
    body = {{coordinate(random), coordinate(random), coordinate(random) + a},
            {}};
  }
  camera = Camera{};
  activeShot = false;
}

Vec repulsion(Vec delta, float charge) {
  const float squared = delta.squared();
  return delta * (charge / (squared * std::sqrt(squared) + epsilon));
}

float wall(float distance) {
  return particleCharge * distance /
         (std::abs(distance) * distance * distance + epsilon);
}

void contain(float &coordinate, float &speed, float low, float high) {
  if (coordinate < low + radius) {
    coordinate = low + radius;
    speed = std::abs(speed) * 0.5f;
  } else if (coordinate > high - radius) {
    coordinate = high - radius;
    speed = -std::abs(speed) * 0.5f;
  }
}

void updateParticles(const Body *previous, Body *next, int n, Vec eye,
                     const Body *projectile) {
  int idx = 0;
  const int offset = 1;
  while (idx < n) {
    const Vec p = previous[idx].position;
    Vec force = {wall(p.x + a) + wall(p.x - a), wall(p.y + a) + wall(p.y - a),
                 wall(p.z) + wall(p.z - 2 * a)};
    for (int j = 0; j < n; ++j) {
      if (j != idx) {
        force = force + repulsion(p - previous[j].position, particleCharge);
      }
    }
    force = force + repulsion(p - eye, cameraCharge);
    if (projectile) {
      force = force + repulsion(p - projectile->position, shotCharge);
    }
    Vec velocity =
        previous[idx].velocity * damping + force * (k * particleCharge * dt);
    velocity.z -= gravity * dt;
    Vec position = p + velocity * dt;
    contain(position.x, velocity.x, -a, a);
    contain(position.y, velocity.y, -a, a);
    contain(position.z, velocity.z, 0, 2 * a);
    next[idx] = {position, velocity};
    idx += offset;
  }
}

void computeField(const Body *bodies, int n, const Body *projectile,
                  Pixel *pixels, int side) {
  int idx = 0;
  const int offset = 1;
  const float step = 2 * a / (side - 1);
  while (idx < side * side) {
    const int column = idx % side;
    const int row = idx / side;
    const Vec sample = {column * step - a, row * step - a, shiftZ};
    float sum = 0;
    for (int j = 0; j < n; ++j) {
      sum +=
          particleCharge / ((bodies[j].position - sample).squared() + epsilon);
    }
    if (projectile) {
      sum += shotCharge / ((projectile->position - sample).squared() + epsilon);
    }
    const float intensity = k * sum;
    pixels[idx] = {0, static_cast<GLubyte>(std::min(160.f, intensity * 0.22f)),
                   static_cast<GLubyte>(std::min(255.f, intensity))};
    idx += offset;
  }
}

void rotateCamera(float yaw, float pitch) {
  camera.yaw += yaw;
  camera.pitch = std::max(-1.56f, std::min(1.56f, camera.pitch + pitch));
}

void advance() {
  constexpr float turn = 1.6f * dt;
  rotateCamera(turn * (arrows[GLUT_KEY_LEFT] - arrows[GLUT_KEY_RIGHT]),
               turn * (arrows[GLUT_KEY_UP] - arrows[GLUT_KEY_DOWN]));
  const Vec right = {std::sin(camera.yaw), -std::cos(camera.yaw), 0};
  Vec move = camera.direction() * (keys['w'] - keys['s']) +
             right * (keys['d'] - keys['a']);
  move.z += keys['e'] - keys['q'];
  if (move.squared() > 0) {
    camera.position =
        camera.position + move * (12.f * dt / std::sqrt(move.squared()));
  }
  updateParticles(particles.data(), nextParticles.data(), count,
                  camera.position, activeShot ? &shot : nullptr);
  particles.swap(nextParticles);
  if (activeShot) {
    shot.position = shot.position + shot.velocity * dt;
  }
}

void texture(GLuint &id, int side, const Pixel *data, GLint wrap) {
  glGenTextures(1, &id);
  glBindTexture(GL_TEXTURE_2D, id);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrap);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrap);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, side, side, 0, GL_RGB,
               GL_UNSIGNED_BYTE, data);
}

struct Vertex {
  Vec normal;
  float u, v;
};

void prepareScene() {
  glClearColor(0.008f, 0.012f, 0.03f, 1);
  glEnable(GL_DEPTH_TEST);
  glEnable(GL_NORMALIZE);
  glEnable(GL_LIGHT0);
  glEnable(GL_COLOR_MATERIAL);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  texture(floorTexture, resolution, nullptr, GL_CLAMP_TO_EDGE);

  constexpr int side = 128;
  std::array<Pixel, side * side> pattern;
  for (int y = 0; y < side; ++y) {
    for (int x = 0; x < side; ++x) {
      const float u = 2 * pi * x / side, v = 2 * pi * y / side;
      const float wave =
          0.5f + 0.5f * std::sin(6 * u + 3 * std::sin(4 * v) + 5 * v);
      pattern[y * side + x] = {255, static_cast<GLubyte>(115 + 126 * wave),
                               static_cast<GLubyte>(18 + 74 * wave)};
    }
  }
  texture(sphereTexture, side, pattern.data(), GL_REPEAT);

  constexpr int rings = 16, sectors = 24;
  std::vector<Vertex> vertices;
  std::vector<GLushort> indices;
  for (int j = 0; j <= rings; ++j) {
    const float v = float(j) / rings;
    const float latitude = pi * (v - 0.5f);
    for (int i = 0; i <= sectors; ++i) {
      const float u = float(i) / sectors;
      const float angle = 2 * pi * u;
      vertices.push_back(
          {{std::cos(latitude) * std::cos(angle),
            std::cos(latitude) * std::sin(angle), std::sin(latitude)},
           u,
           v});
      if (i < sectors && j < rings) {
        const GLushort first = j * (sectors + 1) + i;
        const GLushort above = first + sectors + 1;
        const GLushort second = first + 1, diagonal = above + 1;
        indices.insert(indices.end(),
                       {first, second, above, second, diagonal, above});
      }
    }
  }
  indexCount = static_cast<GLsizei>(indices.size());
  glGenBuffers(1, &vertexBuffer);
  glBindBuffer(GL_ARRAY_BUFFER, vertexBuffer);
  glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(Vertex),
               vertices.data(), GL_STATIC_DRAW);
  glGenBuffers(1, &indexBuffer);
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBuffer);
  glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size() * sizeof(GLushort),
               indices.data(), GL_STATIC_DRAW);
  glVertexPointer(3, GL_FLOAT, sizeof(Vertex), nullptr);
  glNormalPointer(GL_FLOAT, sizeof(Vertex), nullptr);
  glTexCoordPointer(2, GL_FLOAT, sizeof(Vertex),
                    reinterpret_cast<void *>(offsetof(Vertex, u)));
}

void drawCube() {
  const Vec corners[] = {{-a, -a, 0}, {a, -a, 0}, {a, a, 0}, {-a, a, 0}};
  glEnable(GL_TEXTURE_2D);
  glBindTexture(GL_TEXTURE_2D, floorTexture);
  glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, resolution, resolution, GL_RGB,
                  GL_UNSIGNED_BYTE, field.data());
  glColor3f(1, 1, 1);
  glBegin(GL_QUADS);
  for (Vec p : corners) {
    glTexCoord2f(p.x > 0, p.y > 0);
    glVertex3f(p.x, p.y, 0);
  }
  glEnd();
  glDisable(GL_TEXTURE_2D);
  glColor3f(0.46f, 0.62f, 0.8f);
  glBegin(GL_LINES);
  for (int i = 0; i < 4; ++i) {
    const Vec p = corners[i], q = corners[(i + 1) % 4];
    for (float z : {0.f, 2 * a}) {
      glVertex3f(p.x, p.y, z);
      glVertex3f(q.x, q.y, z);
    }
    glVertex3f(p.x, p.y, 0);
    glVertex3f(p.x, p.y, 2 * a);
  }
  glEnd();
}

void drawSphere(Vec p, float size) {
  glPushMatrix();
  glTranslatef(p.x, p.y, p.z);
  glScalef(size, size, size);
  glDrawElements(GL_TRIANGLES, indexCount, GL_UNSIGNED_SHORT, nullptr);
  glPopMatrix();
}

void display() {
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  glMatrixMode(GL_MODELVIEW);
  glLoadIdentity();
  const GLfloat light[] = {-0.4f, 0.7f, 1.f, 0.f};
  glLightfv(GL_LIGHT0, GL_POSITION, light);
  const Vec eye = camera.position, target = eye + camera.direction();
  gluLookAt(eye.x, eye.y, eye.z, target.x, target.y, target.z, 0, 0, 1);
  drawCube();
  glEnableClientState(GL_VERTEX_ARRAY);
  glEnableClientState(GL_NORMAL_ARRAY);
  glEnableClientState(GL_TEXTURE_COORD_ARRAY);
  glEnable(GL_LIGHTING);
  glEnable(GL_TEXTURE_2D);
  glBindTexture(GL_TEXTURE_2D, sphereTexture);
  glColor3f(1, 1, 1);
  for (const Body &body : particles) {
    drawSphere(body.position, radius);
  }
  glDisable(GL_TEXTURE_2D);
  glDisable(GL_LIGHTING);
  if (activeShot) {
    glColor3f(0.25f, 1, 0.86f);
    drawSphere(shot.position, 0.25f);
  }
  glDisableClientState(GL_TEXTURE_COORD_ARRAY);
  glDisableClientState(GL_NORMAL_ARRAY);
  glDisableClientState(GL_VERTEX_ARRAY);
  glutSwapBuffers();
}

void reshape(int w, int h) {
  width = std::max(1, w);
  height = std::max(1, h);
  glViewport(0, 0, width, height);
  glMatrixMode(GL_PROJECTION);
  glLoadIdentity();
  gluPerspective(55, double(width) / height, 0.05, 1000);
  glMatrixMode(GL_MODELVIEW);
}

void shoot() {
  shot.velocity = camera.direction() * shotSpeed;
  shot.position = camera.position + shot.velocity;
  activeShot = true;
}

void look(int x, int y) {
  if (pressedButton == -1) {
    return;
  }
  const int dx = x - lastX, dy = y - lastY;
  if (!dragging && dx * dx + dy * dy < 25) {
    return;
  }
  dragging = true;
  rotateCamera(-dx * 0.005f, -dy * 0.005f);
  lastX = x;
  lastY = y;
}

void mouse(int button, int state, int x, int y) {
  if (button != GLUT_LEFT_BUTTON && button != GLUT_RIGHT_BUTTON) {
    return;
  }
  if (state == GLUT_DOWN) {
    pressedButton = button;
    dragging = false;
    lastX = x;
    lastY = y;
  } else if (button == pressedButton) {
    look(x, y);
    if (button == GLUT_LEFT_BUTTON && !dragging) {
      shoot();
    }
    pressedButton = -1;
  }
}

void specialKey(int code, bool down) {
  if (code >= GLUT_KEY_LEFT && code <= GLUT_KEY_DOWN) {
    arrows[code] = down;
  }
}

void key(unsigned char code, int down) {
  if (code >= 'A' && code <= 'Z') {
    code += 'a' - 'A';
  }
  if (down && code == 27) {
    std::exit(0);
  }
  if (down && code == 'r') {
    reset();
  }
  if (down && code == ' ' && !keys[code]) {
    shoot();
  }
  keys[code] = down;
}

void tick(int) {
  using Clock = std::chrono::steady_clock;
  static auto previous = Clock::now();
  static double accumulated = 0;
  const auto now = Clock::now();
  accumulated +=
      std::min(0.1, std::chrono::duration<double>(now - previous).count());
  previous = now;
  while (accumulated >= dt) {
    advance();
    accumulated -= dt;
  }
  computeField(particles.data(), count, activeShot ? &shot : nullptr,
               field.data(), resolution);
  glutPostRedisplay();
  glutTimerFunc(10, tick, 0);
}

int main(int argc, char **argv) {
#ifndef __APPLE__
  if (!std::getenv("DISPLAY")) {
    std::fprintf(stderr, "ERROR: DISPLAY is not set\n");
    return 0;
  }
#endif
  glutInit(&argc, argv);
  glutInitDisplayMode(GLUT_RGB | GLUT_DOUBLE | GLUT_DEPTH);
  glutInitWindowSize(width, height);
  glutCreateWindow("Lab 6 | WASD, Q/E: move | Arrows / drag: look | "
                   "Space / click: shoot | R: reset | Esc: exit");
#ifndef __APPLE__
  if (glewInit() != GLEW_OK) {
    std::fprintf(stderr, "ERROR: cannot initialize GLEW\n");
    return 0;
  }
#endif
  reset();
  prepareScene();
  if (glGetError() != GL_NO_ERROR) {
    std::fprintf(stderr, "ERROR: cannot initialize OpenGL scene\n");
    return 0;
  }
  glutDisplayFunc(display);
  glutReshapeFunc(reshape);
  glutMouseFunc(mouse);
  glutMotionFunc(look);
  glutIgnoreKeyRepeat(1);
  glutSpecialFunc([](int code, int, int) { specialKey(code, true); });
  glutSpecialUpFunc([](int code, int, int) { specialKey(code, false); });
  glutKeyboardFunc([](unsigned char code, int, int) { key(code, true); });
  glutKeyboardUpFunc([](unsigned char code, int, int) { key(code, false); });
  tick(0);
  glutMainLoop();
  return 0;
}
