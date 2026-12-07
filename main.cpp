#include "iteration.h"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <new>
#include <string>

using namespace std;

bool read_values(istream& input, vector<double>& values) {
    for (double& value : values)
        if (!(input >> value) || !isfinite(value)) return false;
    return true;
}

void print_system(const vector<double>& a, const vector<double>& b, int count) {
    int n = static_cast<int>(b.size());
    cout << fixed << setprecision(2);
    for (int i = 0; i < n; ++i) {
        if (i == count && i < n - 1) {
            cout << "...\n";
            i = n - 1;
        }
        for (int j = 0; j < count; ++j)
            cout << setw(10) << a[i * n + j] << ' ';
        if (count < n - 1) cout << "... ";
        if (count < n) cout << setw(10) << a[i * n + n - 1];
        cout << " | " << b[i] << '\n';
    }
    cout << scientific << setprecision(7);
}

void print_vector(const string& name, const vector<double>& v, int count) {
    cout << name << " = ";
    for (int i = 0; i < count; ++i) cout << v[i] << ' ';
    if (count + 1 < static_cast<int>(v.size())) cout << "... ";
    if (count < static_cast<int>(v.size())) cout << v.back();
    cout << '\n';
}

void print_result(const vector<double>& x, const vector<double>& r, int count,
                  bool known_solution, double seconds) {
    int n = static_cast<int>(x.size());
    print_vector("x", x, count);
    print_vector("Ax - b", r, count);
    double l1 = 0, l2 = 0;
    for (double value : r) {
        l1 += abs(value);
        l2 = hypot(l2, value);
    }
    cout << "Residual L1: " << l1
         << "\nResidual L2: " << l2 << "\nResidual max: " << max_norm(r)
         << "\nMean absolute residual: " << l1 / n << '\n';
    if (known_solution) {
        vector<double> error(n);
        for (int i = 0; i < n; ++i) error[i] = exact_value(i) - x[i];
        print_vector("Exact x - computed x", error, count);
        cout << "Max solution error: " << max_norm(error) << '\n';
    }
    cout << "Solver time (seconds): " << seconds << '\n';
}

int main() try {
    cout << "0 - keyboard, 1 - file, 2 - random, 3 - formula\nMode: ";
    int mode, n, count;
    double eps;
    if (!(cin >> mode) || mode < 0 || mode > 3) {
        cerr << "Invalid mode.\n";
        return 1;
    }
    ifstream file;
    if (mode == 1) {
        string path;
        cout << "File name (n, then rows of A with b at the end): ";
        getline(cin >> ws, path);
        file.open(path);
        if (!file) {
            cerr << "Cannot open file.\n";
            return 1;
        }
    } else {
        cout << "Matrix size n: ";
    }
    istream& input = mode == 1 ? static_cast<istream&>(file) : cin;
    // При таком ограничении индекс i * n + j помещается в int.
    if (!(input >> n) || n < 1 || n > 46340) {
        cerr << "Invalid matrix size.\n";
        return 1;
    }
    vector<double> a(n * n), b(n);
    if (mode == 0) {
        cout << "Enter A row by row, then vector b:\n";
        if (!read_values(cin, a) || !read_values(cin, b)) {
            cerr << "Invalid matrix or right-hand side.\n";
            return 1;
        }
    } else if (mode == 1) {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                double& value = a[i * n + j];
                if (!(file >> value) || !isfinite(value)) {
                    cerr << "Invalid matrix in file.\n";
                    return 1;
                }
            }
            if (!(file >> b[i]) || !isfinite(b[i])) {
                cerr << "Invalid right-hand side in file.\n";
                return 1;
            }
        }
    } else {
        generate_system(a, b, mode == 2);
    }
    cout << "Display size (1 to n): ";
    if (!(cin >> count) || count < 1 || count > n) {
        cerr << "Invalid display size.\n";
        return 1;
    }
    print_system(a, b, count);
    cout << "0 - simple iteration\n1 - Gauss without pivoting\n"
         << "2 - Gauss: search column\n3 - Gauss: search row\n"
         << "4 - Gauss: search remaining matrix\n5 - compare Gauss variants\nMethod: ";
    int method;
    if (!(cin >> method) || method < 0 || method > 5) {
        cerr << "Invalid method.\n";
        return 1;
    }
    vector<double> x, r(n);
    if (method == 0) {
        cout << "Residual tolerance: ";
        if (!(cin >> eps) || !isfinite(eps) || eps <= 0) {
            cerr << "Invalid tolerance.\n";
            return 1;
        }
        auto start = chrono::steady_clock::now();
        int steps = simple_iteration(a, b, eps, x, r);
        chrono::duration<double> elapsed = chrono::steady_clock::now() - start;
        if (steps < 0) {
            cerr << "Requested tolerance was not reached. Final residual norm: " << max_norm(r) << '\n';
            return 1;
        }
        cout << "Iterations: " << steps << '\n';
        print_result(x, r, count, mode >= 2, elapsed.count());
        return 0;
    }

    const pivot_mode variants[] = {pivot_mode::none, pivot_mode::column, pivot_mode::row, pivot_mode::full};
    const char* names[] = {"no pivoting", "column search", "row search", "full search"};
    bool solved = false;
    for (int i = 0; i < 4; ++i) {
        if (method != 5 && method != i + 1) continue;
        cout << "\nGauss (" << names[i] << ")\n";
        vector<double> work_a = a, work_b = b;
        auto start = chrono::steady_clock::now();
        bool success = gauss(work_a, work_b, x, variants[i]);
        chrono::duration<double> elapsed = chrono::steady_clock::now() - start;
        if (!success) {
            cout << "Cannot solve with this variant: small pivot or numerical overflow.\n";
            continue;
        }
        solved = true;
        cout << "Upper triangular system (current column order):\n";
        print_system(work_a, work_b, count);
        residual(a, b, x, r);
        print_result(x, r, count, mode >= 2, elapsed.count());
    }
    return solved ? 0 : 1;
} catch (const bad_alloc&) {
    cerr << "Not enough memory for this system.\n";
    return 1;
}
