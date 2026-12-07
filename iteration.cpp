#include "iteration.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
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

// Поиск в столбце меняет строку, поиск в строке меняет столбец.
static int pivot_in_column(const vector<double>& a, int n, int k) {
    int best = k;
    for (int i = k + 1; i < n; ++i)
        if (std::abs(a[i * n + k]) > std::abs(a[best * n + k])) best = i;
    return best;
}

static int pivot_in_row(const vector<double>& a, int n, int k) {
    int best = k;
    for (int j = k + 1; j < n; ++j)
        if (std::abs(a[k * n + j]) > std::abs(a[k * n + best])) best = j;
    return best;
}

static void pivot_in_matrix(const vector<double>& a, int n, int k, int& row, int& col) {
    double largest = std::abs(a[k * n + k]);
    for (int i = k; i < n; ++i) {
        for (int j = k; j < n; ++j) {
            double value = std::abs(a[i * n + j]);
            if (value > largest) {
                largest = value;
                row = i;
                col = j;
            }
        }
    }
}

bool gauss(vector<double>& a, vector<double>& b, vector<double>& x, pivot_mode mode) {
    int n = static_cast<int>(b.size());
    vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    double threshold = max_norm(a) * std::numeric_limits<double>::epsilon() * n;

    // Прямой ход. На шаге k обнуляем элементы под диагональю в столбце k.
    for (int k = 0; k < n; ++k) {
        int row = k, col = k;
        if (mode == pivot_mode::column) row = pivot_in_column(a, n, k);
        if (mode == pivot_mode::row) col = pivot_in_row(a, n, k);
        if (mode == pivot_mode::full) pivot_in_matrix(a, n, k, row, col);
        double pivot = a[row * n + col];
        if (!std::isfinite(pivot) || std::abs(pivot) <= threshold) return false;
        if (row != k) {
            for (int j = 0; j < n; ++j) std::swap(a[row * n + j], a[k * n + j]);
            std::swap(b[row], b[k]);
        }
        if (col != k) {
            for (int i = 0; i < n; ++i) std::swap(a[i * n + col], a[i * n + k]);
            std::swap(order[col], order[k]);
        }
        for (int i = k + 1; i < n; ++i) {
            double factor = a[i * n + k] / pivot;
            a[i * n + k] = 0;
            for (int j = k + 1; j < n; ++j)
                a[i * n + j] -= factor * a[k * n + j];
            b[i] -= factor * b[k];
        }
    }

    // Обратный ход. order[j] хранит исходный номер неизвестной.
    x.resize(n);
    for (int i = n - 1; i >= 0; --i) {
        double sum = b[i];
        for (int j = i + 1; j < n; ++j)
            sum -= a[i * n + j] * x[order[j]];
        x[order[i]] = sum / a[i * n + i];
        if (!std::isfinite(x[order[i]])) return false;
    }
    return true;
}
