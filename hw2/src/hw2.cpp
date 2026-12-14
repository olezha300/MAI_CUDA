#include <cstddef>
#include <iomanip>
#include <ios>
#include <iostream>
#include <utility>
#include <vector>

void bubble_sort(std::vector<float> &vec) {
  if (vec.size() < 2) {
    return;
  }
  for (size_t i = 0; i < vec.size() - 1; ++i) {
    bool flag = 0;
    for (size_t j = 1; j < vec.size() - i; ++j) {
      if (vec[j - 1] > vec[j]) {
        std::swap(vec[j - 1], vec[j]);
        flag = 1;
      }
    }
    if (flag == 0) {
      return;
    }
  }
  return;
}

int main() {
  size_t n;
  std::cin >> n;
  std::vector<float> ans(n);
  for (size_t i = 0; i < n; ++i) {
    std::cin >> ans[i];
  }
  bubble_sort(ans);
  for (float el : ans) {
    std::cout << std::scientific << std::setprecision(6) << el << ' ';
  }
  return 0;
}
