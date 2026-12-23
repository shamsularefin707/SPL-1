#pragma once

#include <vector>
#include <cstddef>
#include <cmath>
#include <stdexcept>
#include <string>

namespace fer {

class Matrix {
public:
    Matrix() : rows_(0), cols_(0) {}
    Matrix(size_t rows, size_t cols, double initialValue = 0.0)
        : rows_(rows), cols_(cols), data_(rows * cols, initialValue) {}

    size_t rows() const noexcept { return rows_; }
    size_t cols() const noexcept { return cols_; }
    size_t size() const noexcept { return data_.size(); }
    bool empty() const noexcept { return data_.empty(); }

    double& operator()(size_t r, size_t c) {
        return data_[r * cols_ + c];
    }

    const double& operator()(size_t r, size_t c) const {
        return data_[r * cols_ + c];
    }

    double* data() noexcept { return data_.data(); }
    const double* data() const noexcept { return data_.data(); }

    const std::vector<double>& rawData() const noexcept { return data_; }
    std::vector<double>& rawData() noexcept { return data_; }

    std::vector<double> getRow(size_t r) const;

    void setRow(size_t r, const std::vector<double>& row);

    std::vector<double> getCol(size_t c) const;

    void setCol(size_t c, const std::vector<double>& col);

private:
    size_t rows_{0};
    size_t cols_{0};
    std::vector<double> data_;
};

namespace math {

double dotProduct(const std::vector<double>& u, const std::vector<double>& v);

double normL2(const std::vector<double>& v);

std::vector<double> normalize(const std::vector<double>& v);

std::vector<double> subtract(const std::vector<double>& u, const std::vector<double>& v);

std::vector<double> add(const std::vector<double>& u, const std::vector<double>& v);

std::vector<double> scale(const std::vector<double>& v, double scalar);

double euclideanDistance(const std::vector<double>& u, const std::vector<double>& v);

double euclideanDistanceSq(const std::vector<double>& u, const std::vector<double>& v);

std::vector<double> matVecMul(const Matrix& A, const std::vector<double>& x);

std::vector<double> matTransVecMul(const Matrix& A, const std::vector<double>& x);

Matrix matMul(const Matrix& A, const Matrix& B);

Matrix transpose(const Matrix& A);

bool isFinite(const std::vector<double>& v);

bool isFinite(const Matrix& M);

} // namespace math

} // namespace fer
