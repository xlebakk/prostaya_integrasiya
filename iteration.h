#pragma once
#include <vector>

using std::vector;

double exact_value(int i);
void generate_system(vector<double>& a, vector<double>& b, bool random_fill);
void residual(const vector<double>& a, const vector<double>& b,
              const vector<double>& x, vector<double>& r);
double max_norm(const vector<double>& v);
int simple_iteration(const vector<double>& a, const vector<double>& b,
                     double eps, vector<double>& x, vector<double>& r);

enum class pivot_mode { none, column, row, full };
bool gauss(vector<double>& a, vector<double>& b, vector<double>& x, pivot_mode mode);
