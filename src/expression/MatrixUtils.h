#pragma once

#include <vector>
#include <cstddef>
#include <cmath>
#include <stdexcept>
#include <string>

namespace fer {

/**
 * @brief Dense 2D row-major matrix stored in contiguous memory.
 */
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

    /// Extracts a row as a std::vector<double>.
    std::vector<double> getRow(size_t r) const;

    /// Sets a row from a std::vector<double>.
    void setRow(size_t r, const std::vector<double>& row);

    /// Extracts a column as a std::vector<double>.
    std::vector<double> getCol(size_t c) const;

    /// Sets a column from a std::vector<double>.
    void setCol(size_t c, const std::vector<double>& col);

private:
    size_t rows_{0};
    size_t cols_{0};
    std::vector<double> data_;
};

/**
 * @brief Collection of fundamental numerical linear algebra operations implemented from scratch.
 */
namespace math {

/// Computes inner/dot product of two vectors: sum(u[i] * v[i]).
double dotProduct(const std::vector<double>& u, const std::vector<double>& v);

/// Computes Euclidean L2 norm: sqrt(sum(v[i]^2)).
double normL2(const std::vector<double>& v);

/// Normalizes a vector to unit length (L2 norm = 1.0). Returns unit vector.
std::vector<double> normalize(const std::vector<double>& v);

/// Computes vector difference: u - v.
std::vector<double> subtract(const std::vector<double>& u, const std::vector<double>& v);

/// Computes vector addition: u + v.
std::vector<double> add(const std::vector<double>& u, const std::vector<double>& v);

/// Multiplies a vector by a scalar: c * v.
std::vector<double> scale(const std::vector<double>& v, double scalar);

/// Computes Euclidean distance between two vectors: sqrt(sum((u[i] - v[i])^2)).
double euclideanDistance(const std::vector<double>& u, const std::vector<double>& v);

/// Computes squared Euclidean distance: sum((u[i] - v[i])^2).
double euclideanDistanceSq(const std::vector<double>& u, const std::vector<double>& v);

/// Matrix-vector multiplication: y = A * x.
std::vector<double> matVecMul(const Matrix& A, const std::vector<double>& x);

/// Transpose matrix-vector multiplication: y = A^T * x.
std::vector<double> matTransVecMul(const Matrix& A, const std::vector<double>& x);

/// Computes matrix multiplication: C = A * B.
Matrix matMul(const Matrix& A, const Matrix& B);

/// Computes transpose: A^T.
Matrix transpose(const Matrix& A);

/// Validates that all entries in a vector are finite (not NaN or Inf).
bool isFinite(const std::vector<double>& v);

/// Validates that all entries in a matrix are finite (not NaN or Inf).
bool isFinite(const Matrix& M);

} // namespace math

} // namespace fer
