#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <ios>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

void input(std::vector<double> &matrix, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      std::cin >> matrix[j * n + i];
    }
    matrix[n * n + i * (n + 1)] = 1;
  }
}

void output_1D(const std::vector<double> &matrix) {
  for (std::size_t i = 0; i < matrix.size(); ++i) {
    std::cout << matrix[i] << ' ';
  }
  std::cout << '\n';
}

void output_2D(const std::vector<double> &matrix, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < 2 * n; ++j) {
      std::cout << matrix[j * n + i] << ' ';
      if (j == n - 1) {
        std::cout << "| ";
      }
    }
    std::cout << '\n';
  }
}

void output_inverse(const std::vector<double> &matrix, std::size_t n) {
  std::cout.precision(10);
  std::cout << std::scientific;
  for (std::size_t i = n * n; i < n * n + n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      std::cout << matrix[j * n + i] << ' ';
    }
    std::cout << '\n';
  }
}

std::size_t row_idx_max_el(const std::vector<double> &matrix, std::size_t n,
                           std::size_t k) {
  auto mx_el = std::max_element(
      matrix.begin() + k * n + k, matrix.begin() + k * n + n,
      [](double a, double b) { return std::abs(a) < std::abs(b); });
  return (mx_el - matrix.begin()) % n;
}

void row_swap(std::vector<double> &matrix, std::size_t n,
              std::size_t first_row_idx, std::size_t second_row_idx) {
  for (std::size_t i = 0; i < 2 * n; ++i) {
    std::swap(matrix[i * n + first_row_idx], matrix[i * n + second_row_idx]);
  }
}

void row_norm(std::vector<double> &matrix, std::size_t n, std::size_t k) {
  double p = matrix[k * (n + 1)];
  for (std::size_t i = 0; i < 2 * n; ++i) {
    matrix[i * n + k] /= p;
  }
}

void elimination_column(std::vector<double> &matrix, std::size_t n,
                        std::size_t k) {
  for (std::size_t i = 0; i < n; ++i) {
    if (i == k) {
      continue;
    }
    double a_ik = matrix[k * n + i];
    for (std::size_t j = 0; j < 2 * n; ++j) {
      matrix[j * n + i] = matrix[j * n + i] - matrix[j * n + k] * a_ik;
    }
  }
}

void inverse_matrix(std::vector<double> &matrix, std::size_t n) {
  for (std::size_t k = 0; k < n; ++k) {
    std::size_t row_mx = row_idx_max_el(matrix, n, k);
    row_swap(matrix, n, k, row_mx);
    if (matrix[k * (n + 1)] == 0) {
      throw std::runtime_error("ERROR: devide by zero");
    }
    row_norm(matrix, n, k);
    elimination_column(matrix, n, k);
  }
}

int main() {
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);

  std::size_t n;
  std::cin >> n;
  std::vector<double> matrix(n * 2 * n);

  input(matrix, n);
  try {
    inverse_matrix(matrix, n);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 0;
  }
  output_inverse(matrix, n);
  return 0;
}