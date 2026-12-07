#include "iteration.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

double exact_value(int i) {
    return i % 2 == 0 ? 1.0 : -1.0;
}

void generate_system(vector<double>& a, vector<double>& b, bool random_fill) {
    int n = static_cast<int>(b.size());
    std::mt19937 generator(std::random_device{}());
    std::uniform_int_distribution<int> number(-5, 5);
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            double value = random_fill ? number(generator) : 1.0 / (1.0 + i + j);
            a[i * n + j] = a[j * n + i] = value;
        }
    }
    for (int i = 0; i < n; ++i) {
        if (random_fill) {
            // Положительная диагональ с запасом обеспечивает сходимость.
            double sum = 0;
            for (int j = 0; j < n; ++j)
                if (j != i) sum += std::abs(a[i * n + j]);
            a[i * n + i] = 2 * sum + 1;
        }
        b[i] = 0;
        for (int j = 0; j < n; ++j)
            b[i] += a[i * n + j] * exact_value(j);
    }
}

void residual(const vector<double>& a, const vector<double>& b,
              const vector<double>& x, vector<double>& r) {
    int n = static_cast<int>(b.size());
    for (int i = 0; i < n; ++i) {
        double sum = 0;
        for (int j = 0; j < n; ++j)
            sum += a[i * n + j] * x[j];
        r[i] = sum - b[i];
    }
}

double max_norm(const vector<double>& v) {
    double result = 0;
    for (double value : v) {
        if (!std::isfinite(value)) return std::numeric_limits<double>::infinity();
        result = std::max(result, std::abs(value));
    }
    return result;
}

int simple_iteration(const vector<double>& a, const vector<double>& b,
                     double eps, vector<double>& x, vector<double>& r) {
    int n = static_cast<int>(b.size());
    x.assign(n, 0);
    r.resize(n);
    double matrix_norm = 0;
    for (int i = 0; i < n; ++i) {
        double sum = 0;
        for (int j = 0; j < n; ++j)
            sum += std::abs(a[i * n + j]);
        matrix_norm = std::max(matrix_norm, sum);
        r[i] = -b[i]; // При x = 0 невязка Ax - b равна -b.
    }
    if (max_norm(r) <= eps) return 0;
    if (matrix_norm == 0 || !std::isfinite(matrix_norm)) return -1;
    const double tau = 1.0 / matrix_norm;
    const int max_iterations = 10000;
    for (int step = 1; step <= max_iterations; ++step) {
        for (int i = 0; i < n; ++i)
            x[i] -= tau * r[i];
        residual(a, b, x, r);
        double error = max_norm(r);
        if (!std::isfinite(error)) return -1;
        if (error <= eps) return step;
    }
    return -1;
}
