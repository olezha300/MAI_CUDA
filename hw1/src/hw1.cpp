#include <cmath>
#include <iomanip>
#include <ios>
#include <iostream>

int main() {
  float a, b, c;
  std::cin >> a >> b >> c;
  float d = b * b - 4 * a * c;
  if (d > 0 && a != 0) {
    std::cout << std::fixed << std::setprecision(6)
              << (-b + std::sqrt(d)) / 2 / a << ' '
              << (-b - std::sqrt(d)) / 2 / a;
  } else if (a == 0.0 && b == 0.0 && c == 0.0) {
    std::cout << "any";
  } else if (a == 0 && b == 0 && c != 0) {
    std::cout << "incorrect";
  } else if (d == 0 && a != 0) {
    if (-b / 2 / a == 0) {
      std::cout << std::fixed << std::setprecision(6) << 0;
    } else {
      std::cout << std::fixed << std::setprecision(6) << -b / 2 / a;
    }
  } else if (d < 0) {
    std::cout << "imaginary";
  } else if (a == 0) {
    std::cout << std::fixed << std::setprecision(6) << -c / b;
  }
  return 0;
}
