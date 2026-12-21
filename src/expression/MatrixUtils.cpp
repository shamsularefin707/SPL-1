#include "MatrixUtils.h"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <numeric>

namespace fer {

std::vector<double> Matrix::getRow(size_t r) const {
    if (r >= rows_) {
        throw std::out_of_range("Matrix::getRow: Row index out of range.");
    }
    auto start = data_.begin() + r * cols_;
    return std::vector<double>(start, start + cols_);
}

void Matrix::setRow(size_t r, const std::vector<double>& row) {
    if (r >= rows_ || row.size() != cols_) {
        throw std::invalid_argument("Matrix::setRow: Incompatible row dimensions.");
    }
    std::copy(row.begin(), row.end(), data_.begin() + r * cols_);
}

std::vector<double> Matrix::getCol(size_t c) const {
    if (c >= cols_) {
        throw std::out_of_range("Matrix::getCol: Column index out of range.");
    }
    std::vector<double> col(rows_);
    for (size_t r = 0; r < rows_; ++r) {
        col[r] = data_[r * cols_ + c];
    }
    return col;
}

void Matrix::setCol(size_t c, const std::vector<double>& col) {
    if (c >= cols_ || col.size() != rows_) {
        throw std::invalid_argument("Matrix::setCol: Incompatible column dimensions.");
    }
    for (size_t r = 0; r < rows_; ++r) {
        data_[r * cols_ + c] = col[r];
    }
}

namespace math {

double dotProduct(const std::vector<double>& u, const std::vector<double>& v) {
    if (u.size() != v.size()) {
        throw std::invalid_argument("dotProduct: Vectors must have identical dimensions.");
    }
    double sum = 0.0;
    const size_t n = u.size();
    for (size_t i = 0; i < n; ++i) {
        sum += u[i] * v[i];
    }
    return sum;
}

double normL2(const std::vector<double>& v) {
    return std::sqrt(dotProduct(v, v));
}

std::vector<double> normalize(const std::vector<double>& v) {
    double n = normL2(v);
    if (n < 1e-12) {
        return std::vector<double>(v.size(), 0.0);
    }
    std::vector<double> res(v.size());
    const double invN = 1.0 / n;
    for (size_t i = 0; i < v.size(); ++i) {
        res[i] = v[i] * invN;
    }
    return res;
}

std::vector<double> subtract(const std::vector<double>& u, const std::vector<double>& v) {
    if (u.size() != v.size()) {
        throw std::invalid_argument("subtract: Vectors must have identical dimensions.");
    }
    std::vector<double> res(u.size());
    for (size_t i = 0; i < u.size(); ++i) {
        res[i] = u[i] - v[i];
    }
    return res;
}

std::vector<double> add(const std::vector<double>& u, const std::vector<double>& v) {
    if (u.size() != v.size()) {
        throw std::invalid_argument("add: Vectors must have identical dimensions.");
    }
    std::vector<double> res(u.size());
    for (size_t i = 0; i < u.size(); ++i) {
        res[i] = u[i] + v[i];
    }
    return res;
}

std::vector<double> scale(const std::vector<double>& v, double scalar) {
    std::vector<double> res(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        res[i] = v[i] * scalar;
    }
    return res;
}

double euclideanDistanceSq(const std::vector<double>& u, const std::vector<double>& v) {
    if (u.size() != v.size()) {
        throw std::invalid_argument("euclideanDistanceSq: Vectors must have identical dimensions.");
    }
    double sum = 0.0;
    const size_t n = u.size();
    for (size_t i = 0; i < n; ++i) {
        double diff = u[i] - v[i];
        sum += diff * diff;
    }
    return sum;
}

double euclideanDistance(const std::vector<double>& u, const std::vector<double>& v) {
    return std::sqrt(euclideanDistanceSq(u, v));
}

std::vector<double> matVecMul(const Matrix& A, const std::vector<double>& x) {
    if (A.cols() != x.size()) {
        throw std::invalid_argument("matVecMul: Matrix columns must equal vector size.");
    }
    std::vector<double> y(A.rows(), 0.0);
    for (size_t r = 0; r < A.rows(); ++r) {
        double sum = 0.0;
        for (size_t c = 0; c < A.cols(); ++c) {
            sum += A(r, c) * x[c];
        }
        y[r] = sum;
    }
    return y;
}

std::vector<double> matTransVecMul(const Matrix& A, const std::vector<double>& x) {
    if (A.rows() != x.size()) {
        throw std::invalid_argument("matTransVecMul: Matrix rows must equal vector size.");
    }
    std::vector<double> y(A.cols(), 0.0);
    for (size_t r = 0; r < A.rows(); ++r) {
        for (size_t c = 0; c < A.cols(); ++c) {
            y[c] += A(r, c) * x[r];
        }
    }
    return y;
}

Matrix matMul(const Matrix& A, const Matrix& B) {
    if (A.cols() != B.rows()) {
        throw std::invalid_argument("matMul: Incompatible matrix dimensions.");
    }
    Matrix C(A.rows(), B.cols(), 0.0);
    for (size_t i = 0; i < A.rows(); ++i) {
        for (size_t k = 0; k < A.cols(); ++k) {
            double aik = A(i, k);
            for (size_t j = 0; j < B.cols(); ++j) {
                C(i, j) += aik * B(k, j);
            }
        }
    }
    return C;
}

Matrix transpose(const Matrix& A) {
    Matrix At(A.cols(), A.rows());
    for (size_t r = 0; r < A.rows(); ++r) {
        for (size_t c = 0; c < A.cols(); ++c) {
            At(c, r) = A(r, c);
        }
    }
    return At;
}

bool isFinite(const std::vector<double>& v) {
    for (double val : v) {
        if (!std::isfinite(val)) return false;
    }
    return true;
}

bool isFinite(const Matrix& M) {
    for (double val : M.rawData()) {
        if (!std::isfinite(val)) return false;
    }
    return true;
}

} // namespace math
} // namespace fer
