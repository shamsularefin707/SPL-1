#include "PCA.h"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <numeric>

namespace fer {

std::vector<double> PCAModel::project(const std::vector<double>& centeredVector) const {
    if (centeredVector.size() != static_cast<size_t>(inputDimension)) {
        throw std::invalid_argument("PCAModel::project: Incompatible centered vector dimension.");
    }
    std::vector<double> omega(eigenfaces.size());
    for (size_t k = 0; k < eigenfaces.size(); ++k) {
        omega[k] = math::dotProduct(eigenfaces[k], centeredVector);
    }
    return omega;
}

std::vector<double> PCAModel::reconstructCentered(const std::vector<double>& projection) const {
    if (projection.size() != eigenfaces.size()) {
        throw std::invalid_argument("PCAModel::reconstructCentered: Incompatible projection dimension.");
    }
    std::vector<double> recon(inputDimension, 0.0);
    for (size_t k = 0; k < eigenfaces.size(); ++k) {
        const double w = projection[k];
        const auto& u = eigenfaces[k];
        for (size_t d = 0; d < static_cast<size_t>(inputDimension); ++d) {
            recon[d] += w * u[d];
        }
    }
    return recon;
}

std::vector<double> PCAModel::projectRaw(const std::vector<double>& rawVector) const {
    std::vector<double> phi = math::subtract(rawVector, meanVector);
    return project(phi);
}

std::vector<double> PCAModel::reconstructRaw(const std::vector<double>& projection) const {
    std::vector<double> phiRecon = reconstructCentered(projection);
    return math::add(meanVector, phiRecon);
}

std::vector<double> PCAModel::whiten(const std::vector<double>& projection) const {
    std::vector<double> out(projection.size());
    const double eps = 1e-9; // guards against near-zero eigenvalues at the K'th tail
    for (size_t k = 0; k < projection.size(); ++k) {
        double lambda = (k < eigenvalues.size()) ? eigenvalues[k] : eps;
        out[k] = projection[k] / std::sqrt(std::max(lambda, eps));
    }
    return out;
}

double PCAModel::distanceFromFaceSpace(const std::vector<double>& rawVector) const {
    // DFFS (Turk & Pentland 1991): phi = x - mu, phi_hat = sum_k omega_k u_k,
    // DFFS = ||phi - phi_hat||. Reported per pixel (RMS) so it does not depend on image size.
    std::vector<double> phi = math::subtract(rawVector, meanVector);
    std::vector<double> recon = reconstructCentered(project(phi));
    double err = 0.0;
    for (size_t d = 0; d < phi.size(); ++d) {
        const double e = phi[d] - recon[d];
        err += e * e;
    }
    return std::sqrt(err / static_cast<double>(std::max<size_t>(1, phi.size())));
}

void PCAModel::printSummary(std::ostream& os) const {
    os << "--------------------------------------------------------\n";
    os << "  PCA Model Summary\n";
    os << "--------------------------------------------------------\n";
    os << "  Input Dimensions (D):     " << inputDimension << "\n";
    os << "  Training Samples (M):     " << numTrainingSamples << "\n";
    os << "  Retained Components (K):  " << numComponents << "\n";
    os << "  Computational Method:     " 
       << (methodUsed == PCAMethod::FEATURE_SPACE_COVARIANCE 
           ? "Feature-Space Covariance (D x D)" 
           : "Sample-Space Gram Matrix (M x M)") << "\n";
    os << "  Total Variance (Trace):   " << totalVariance << "\n\n";

    double cumVar = 0.0;
    const std::ios::fmtflags savedFlags = os.flags();
    os << std::right;   // a caller may have left std::left set on the stream
    os << "  Top Principal Components:\n";
    os << "    " << std::setw(4) << "No."
       << std::setw(18) << "Eigenvalue"
       << std::setw(14) << "Var. (%)"
       << std::setw(14) << "Cum. (%)" << "\n";

    size_t printK = std::min(static_cast<size_t>(10), eigenvalues.size());
    for (size_t i = 0; i < printK; ++i) {
        cumVar += explainedVarianceRatio[i];
        os << "    " << std::setw(4) << ("#" + std::to_string(i + 1))
           << std::setw(18) << std::fixed << std::setprecision(1) << eigenvalues[i]
           << std::setw(14) << std::fixed << std::setprecision(2) << (explainedVarianceRatio[i] * 100.0)
           << std::setw(14) << std::fixed << std::setprecision(2) << (cumVar * 100.0) << "\n";
    }
    os.flags(savedFlags);
    if (eigenvalues.size() > printK) {
        os << "    ... and " << (eigenvalues.size() - printK) << " more components.\n";
    }
    os << "--------------------------------------------------------\n";
}

std::vector<double> PCA::calculateMean(const std::vector<std::vector<double>>& samples) {
    if (samples.empty()) {
        throw std::invalid_argument("PCA::calculateMean: Samples vector is empty.");
    }
    const size_t M = samples.size();
    const size_t D = samples[0].size();
    std::vector<double> mean(D, 0.0);

    for (size_t i = 0; i < M; ++i) {
        if (samples[i].size() != D) {
            throw std::invalid_argument("PCA::calculateMean: Inconsistent sample dimensions.");
        }
        for (size_t d = 0; d < D; ++d) {
            mean[d] += samples[i][d];
        }
    }

    const double invM = 1.0 / static_cast<double>(M);
    for (size_t d = 0; d < D; ++d) {
        mean[d] *= invM;
    }

    return mean;
}

std::vector<std::vector<double>> PCA::centerData(
    const std::vector<std::vector<double>>& samples,
    const std::vector<double>& mean
) {
    const size_t M = samples.size();
    std::vector<std::vector<double>> centered(M);
    for (size_t i = 0; i < M; ++i) {
        centered[i] = math::subtract(samples[i], mean);
    }
    return centered;
}

void PCA::solveEigenPowerIteration(
    const Matrix& S,
    int K,
    std::vector<double>& outEigenvalues,
    std::vector<std::vector<double>>& outEigenvectors,
    int maxIterations,
    double tolerance
) {
    const size_t N = S.rows();
    if (S.rows() != S.cols() || N == 0) {
        throw std::invalid_argument("solveEigenPowerIteration: Matrix must be square and non-empty.");
    }
    if (K <= 0 || static_cast<size_t>(K) > N) {
        K = static_cast<int>(N);
    }

    Matrix A = S; // Deflated matrix working copy
    outEigenvalues.clear();
    outEigenvectors.clear();
    outEigenvalues.reserve(K);
    outEigenvectors.reserve(K);

    for (int k = 0; k < K; ++k) {
        // Initialize deterministic starting vector with non-zero energy
        std::vector<double> v(N);
        for (size_t i = 0; i < N; ++i) {
            v[i] = std::sin(static_cast<double>(i + 1) * 1.61803398875 + static_cast<double>(k + 1));
        }

        // Project out previously discovered eigenvectors (Modified Gram-Schmidt)
        for (int prev = 0; prev < k; ++prev) {
            double proj = math::dotProduct(v, outEigenvectors[prev]);
            for (size_t i = 0; i < N; ++i) {
                v[i] -= proj * outEigenvectors[prev][i];
            }
        }
        v = math::normalize(v);

        double currentLambda = 0.0;
        for (int iter = 0; iter < maxIterations; ++iter) {
            std::vector<double> w = math::matVecMul(A, v);
            double normW = math::normL2(w);

            if (normW < 1e-14) {
                currentLambda = 0.0;
                break;
            }

            std::vector<double> vNext = math::scale(w, 1.0 / normW);

            // Re-orthogonalize against prior eigenvectors to prevent subspace leakage
            for (int prev = 0; prev < k; ++prev) {
                double proj = math::dotProduct(vNext, outEigenvectors[prev]);
                for (size_t i = 0; i < N; ++i) {
                    vNext[i] -= proj * outEigenvectors[prev][i];
                }
            }
            vNext = math::normalize(vNext);

            // Rayleigh quotient: lambda = v^T * A * v
            double newLambda = math::dotProduct(vNext, math::matVecMul(A, vNext));

            // Check convergence on eigenvector orientation
            double diffPos = math::normL2(math::subtract(vNext, v));
            double diffNeg = math::normL2(math::add(vNext, v));
            v = std::move(vNext);

            if (std::min(diffPos, diffNeg) < tolerance || std::abs(newLambda - currentLambda) < tolerance * 1e-2) {
                currentLambda = newLambda;
                break;
            }
            currentLambda = newLambda;
        }

        // Final Rayleigh quotient using original matrix S to avoid deflation numerical drift
        double finalLambda = math::dotProduct(v, math::matVecMul(S, v));
        if (finalLambda < 0.0) {
            finalLambda = 0.0;
        }

        outEigenvalues.push_back(finalLambda);
        outEigenvectors.push_back(v);

        // Hotelling's Deflation: A <- A - lambda * (v * v^T)
        for (size_t r = 0; r < N; ++r) {
            const double vr = v[r] * finalLambda;
            for (size_t c = 0; c < N; ++c) {
                A(r, c) -= vr * v[c];
            }
        }
    }
}

void PCA::solveEigenJacobi(
    const Matrix& S,
    std::vector<double>& outEigenvalues,
    std::vector<std::vector<double>>& outEigenvectors,
    int maxSweeps,
    double tolerance
) {
    const size_t N = S.rows();
    if (S.rows() != S.cols() || N == 0) {
        throw std::invalid_argument("solveEigenJacobi: Matrix must be square and non-empty.");
    }

    Matrix A = S;
    Matrix V(N, N, 0.0);
    for (size_t i = 0; i < N; ++i) {
        V(i, i) = 1.0;
    }

    for (int sweep = 0; sweep < maxSweeps; ++sweep) {
        // Calculate sum of off-diagonal squares
        double offDiagSum = 0.0;
        for (size_t p = 0; p < N; ++p) {
            for (size_t q = p + 1; q < N; ++q) {
                offDiagSum += A(p, q) * A(p, q);
            }
        }

        if (offDiagSum < tolerance) {
            break;
        }

        for (size_t p = 0; p < N - 1; ++p) {
            for (size_t q = p + 1; q < N; ++q) {
                const double apq = A(p, q);
                if (std::abs(apq) < 1e-15) {
                    continue;
                }

                const double app = A(p, p);
                const double aqq = A(q, q);
                const double tau = (aqq - app) / (2.0 * apq);

                double t = 0.0;
                if (tau >= 0.0) {
                    t = 1.0 / (tau + std::sqrt(1.0 + tau * tau));
                } else {
                    t = -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
                }

                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                const double theta = s / (1.0 + c);

                // Update diagonal elements
                A(p, p) = app - t * apq;
                A(q, q) = aqq + t * apq;
                A(p, q) = 0.0;
                A(q, p) = 0.0;

                // Update off-diagonal elements in rows/cols p and q
                for (size_t r = 0; r < N; ++r) {
                    if (r != p && r != q) {
                        const double arp = A(r, p);
                        const double arq = A(r, q);
                        A(r, p) = arp - s * (arq + theta * arp);
                        A(p, r) = A(r, p);
                        A(r, q) = arq + s * (arp - theta * arq);
                        A(q, r) = A(r, q);
                    }
                }

                // Accumulate eigenvectors in V
                for (size_t r = 0; r < N; ++r) {
                    const double vrp = V(r, p);
                    const double vrq = V(r, q);
                    V(r, p) = vrp - s * (vrq + theta * vrp);
                    V(r, q) = vrq + s * (vrp - theta * vrq);
                }
            }
        }
    }

    // Extract eigenvalues from diagonal and eigenvectors from columns
    struct EigenPair {
        double val;
        std::vector<double> vec;
    };
    std::vector<EigenPair> pairs(N);

    for (size_t i = 0; i < N; ++i) {
        pairs[i].val = std::max(0.0, A(i, i));
        pairs[i].vec = V.getCol(i);
        pairs[i].vec = math::normalize(pairs[i].vec);
    }

    // Sort descending by eigenvalue
    std::sort(pairs.begin(), pairs.end(), [](const EigenPair& a, const EigenPair& b) {
        return a.val > b.val;
    });

    outEigenvalues.resize(N);
    outEigenvectors.resize(N);
    for (size_t i = 0; i < N; ++i) {
        outEigenvalues[i] = pairs[i].val;
        outEigenvectors[i] = pairs[i].vec;
    }
}

void PCA::solveEigenSubspaceIteration(
    const Matrix& S,
    int K,
    std::vector<double>& outEigenvalues,
    std::vector<std::vector<double>>& outEigenvectors,
    int maxIterations,
    double tolerance
) {
    const size_t N = S.rows();
    if (S.rows() != S.cols() || N == 0) {
        throw std::invalid_argument("solveEigenSubspaceIteration: Matrix must be square and non-empty.");
    }
    if (K <= 0 || static_cast<size_t>(K) > N) K = static_cast<int>(N);
    const size_t p = std::min(N, static_cast<size_t>(K) + 16);   // block size (K + guard vectors)

    // Small matrices: the exact Jacobi solver is cheaper and simpler.
    if (N <= 64 || p == N) {
        std::vector<double> vals;
        std::vector<std::vector<double>> vecs;
        solveEigenJacobi(S, vals, vecs);
        outEigenvalues.assign(vals.begin(), vals.begin() + K);
        outEigenvectors.assign(vecs.begin(), vecs.begin() + K);
        return;
    }

    // Modified Gram-Schmidt on p column vectors of length N (stored as p rows).
    auto orthonormalise = [N](std::vector<std::vector<double>>& V) {
        for (size_t j = 0; j < V.size(); ++j) {
            for (size_t i = 0; i < j; ++i) {
                const double proj = math::dotProduct(V[j], V[i]);
                for (size_t n = 0; n < N; ++n) V[j][n] -= proj * V[i][n];
            }
            double nrm = math::normL2(V[j]);
            if (nrm < 1e-300) {                       // degenerate: restart this direction
                for (size_t n = 0; n < N; ++n) V[j][n] = std::cos(1.3 * (n + 1) * (j + 2));
                for (size_t i = 0; i < j; ++i) {
                    const double proj = math::dotProduct(V[j], V[i]);
                    for (size_t n = 0; n < N; ++n) V[j][n] -= proj * V[i][n];
                }
                nrm = math::normL2(V[j]);
            }
            for (size_t n = 0; n < N; ++n) V[j][n] /= nrm;
        }
    };

    // Deterministic start (same style as the power-iteration start vectors).
    std::vector<std::vector<double>> Q(p, std::vector<double>(N));
    for (size_t j = 0; j < p; ++j)
        for (size_t n = 0; n < N; ++n)
            Q[j][n] = std::sin(static_cast<double>(n + 1) * 1.61803398875 + static_cast<double>(j + 1));
    orthonormalise(Q);

    std::vector<double> qRow(p), zRow(p), prevTheta(p, 0.0), theta;
    std::vector<std::vector<double>> Z(p, std::vector<double>(N)), ritz;
    for (int iter = 0; iter < maxIterations; ++iter) {
        // Z = S Q : for every row r of S, zRow = sum_i S(r, i) * Q(i, :)
        std::vector<double> Qt(N * p);                     // Q as N x p, row-major
        for (size_t j = 0; j < p; ++j)
            for (size_t n = 0; n < N; ++n) Qt[n * p + j] = Q[j][n];
        for (size_t r = 0; r < N; ++r) {
            std::fill(zRow.begin(), zRow.end(), 0.0);
            const double* Srow = S.data() + r * N;
            for (size_t i = 0; i < N; ++i) {
                const double a = Srow[i];
                const double* q = Qt.data() + i * p;
                for (size_t j = 0; j < p; ++j) zRow[j] += a * q[j];
            }
            for (size_t j = 0; j < p; ++j) Z[j][r] = zRow[j];
        }

        // Rayleigh-Ritz: H = Q^T Z (p x p, symmetric), H = W diag(theta) W^T
        Matrix H(p, p, 0.0);
        for (size_t a = 0; a < p; ++a)
            for (size_t b = a; b < p; ++b) {
                const double h = 0.5 * (math::dotProduct(Q[a], Z[b]) + math::dotProduct(Q[b], Z[a]));
                H(a, b) = h;
                H(b, a) = h;
            }
        std::vector<std::vector<double>> W;              // rows = eigenvectors of H, sorted desc
        solveEigenJacobi(H, theta, W);

        // Ritz vectors Y = Q W (current best eigenvectors) and next block Z W = S Y.
        ritz.assign(p, std::vector<double>(N, 0.0));
        std::vector<std::vector<double>> next(p, std::vector<double>(N, 0.0));
        for (size_t k = 0; k < p; ++k)
            for (size_t j = 0; j < p; ++j) {
                const double w = W[k][j];
                if (w == 0.0) continue;
                for (size_t n = 0; n < N; ++n) {
                    ritz[k][n] += w * Q[j][n];
                    next[k][n] += w * Z[j][n];
                }
            }

        // Converged when every wanted Ritz value has stopped moving.
        double maxChange = 0.0;
        for (int k = 0; k < K; ++k) {
            const double scale = std::max(std::abs(theta[k]), 1e-300);
            maxChange = std::max(maxChange, std::abs(theta[k] - prevTheta[k]) / scale);
        }
        prevTheta = theta;
        if (iter >= 2 && maxChange < tolerance) break;

        Q = std::move(next);
        orthonormalise(Q);
    }

    outEigenvalues.assign(theta.begin(), theta.begin() + K);
    outEigenvectors.resize(K);
    for (int k = 0; k < K; ++k) {
        outEigenvectors[k] = math::normalize(ritz[k]);
        if (outEigenvalues[k] < 0.0) outEigenvalues[k] = 0.0;
    }
}

PCAModel PCA::fit(
    const std::vector<std::vector<double>>& trainingVectors,
    int numComponents,
    PCAMethod forceMethod
) {
    if (trainingVectors.empty()) {
        throw std::invalid_argument("PCA::fit: Training samples cannot be empty.");
    }

    const size_t M = trainingVectors.size();
    const size_t D = trainingVectors[0].size();
    if (numComponents <= 0) {
        numComponents = static_cast<int>(std::min(M, D));
    }
    numComponents = static_cast<int>(std::min(static_cast<size_t>(numComponents), std::min(M, D)));

    PCAModel model;
    model.inputDimension = static_cast<int>(D);
    model.numComponents = numComponents;
    model.numTrainingSamples = static_cast<int>(M);

    // Step 1: Compute Mean Face Vector Psi
    model.meanVector = calculateMean(trainingVectors);

    // Determine computational formulation
    PCAMethod method = forceMethod;
    if (M < D) {
        method = PCAMethod::SAMPLE_SPACE_GRAM;
    } else {
        method = PCAMethod::FEATURE_SPACE_COVARIANCE;
    }
    model.methodUsed = method;

    // Step 2 (Gram path only): Center Training Samples: Phi_i = Gamma_i - Psi.
    // The covariance path centres a small block at a time instead (saves M x D doubles).
    std::vector<std::vector<double>> centered;
    if (method == PCAMethod::SAMPLE_SPACE_GRAM) {
        centered = centerData(trainingVectors, model.meanVector);
    }

    if (method == PCAMethod::FEATURE_SPACE_COVARIANCE) {
        // C = (1/M) * sum(Phi_i * Phi_i^T), size D x D  (upper triangle, then mirrored)
        //
        // v4: BLOCKED accumulation. The naive loop adds one outer product at a time, so the
        // whole D x D matrix (42 MB for 48x48 faces) streams through memory once PER IMAGE.
        // Here a block of B centred images is kept hot in cache and every row of C is updated
        // with all B images before moving on: identical arithmetic, about B times less memory
        // traffic. (Together with subspace iteration, v4 training on 41k mirrored FER images
        // takes ~55 s on a 2-core laptop CPU, versus ~150 s before.)
        Matrix C(D, D, 0.0);
        const double invM = 1.0 / static_cast<double>(M);
        const size_t B = 48;
        std::vector<double> block(B * D);

        for (size_t start = 0; start < M; start += B) {
            const size_t nb = std::min(B, M - start);
            for (size_t i = 0; i < nb; ++i) {
                const auto& x = trainingVectors[start + i];
                if (x.size() != D) {
                    throw std::invalid_argument("PCA::fit: Inconsistent sample dimensions.");
                }
                for (size_t d = 0; d < D; ++d) block[i * D + d] = x[d] - model.meanVector[d];
            }
            for (size_t r = 0; r < D; ++r) {
                double* Crow = C.data() + r * D;
                for (size_t i = 0; i < nb; ++i) {
                    const double* phi = block.data() + i * D;
                    const double pr = phi[r];
                    if (pr == 0.0) continue;
                    for (size_t c = r; c < D; ++c) { // exploit symmetry
                        Crow[c] += pr * phi[c];
                    }
                }
            }
        }

        // Scale by 1/M and mirror lower triangle
        double trace = 0.0;
        for (size_t r = 0; r < D; ++r) {
            trace += C(r, r) * invM;
            for (size_t c = r; c < D; ++c) {
                C(r, c) *= invM;
                C(c, r) = C(r, c);
            }
        }
        model.totalVariance = trace;

        // Solve top K eigenpairs (v4: subspace iteration; power iteration is kept in the
        // library and in the tests for teaching, see solveEigenSubspaceIteration).
        solveEigenSubspaceIteration(C, numComponents, model.eigenvalues, model.eigenfaces);

    } else {
        // Turk & Pentland Sample-Space Gram matrix: L = A^T * A, size M x M
        // L_mn = Phi_m^T * Phi_n
        Matrix L(M, M, 0.0);
        for (size_t m = 0; m < M; ++m) {
            for (size_t n = m; n < M; ++n) {
                double dot = math::dotProduct(centered[m], centered[n]);
                L(m, n) = dot;
                L(n, m) = dot;
            }
        }

        double trace = 0.0;
        for (size_t m = 0; m < M; ++m) {
            trace += L(m, m);
        }
        model.totalVariance = trace / static_cast<double>(M);

        std::vector<double> muValues;
        std::vector<std::vector<double>> vEigenvectors;
        solveEigenSubspaceIteration(L, numComponents, muValues, vEigenvectors);

        // Convert eigenvectors of L (v_l) into eigenfaces of C (u_l):
        // u_l = sum_{k=1}^M v_lk * Phi_k, then normalized to unit length
        model.eigenvalues.resize(numComponents);
        model.eigenfaces.resize(numComponents, std::vector<double>(D, 0.0));

        for (int l = 0; l < numComponents; ++l) {
            // lambda_l = mu_l / M
            model.eigenvalues[l] = muValues[l] / static_cast<double>(M);

            const auto& vl = vEigenvectors[l];
            auto& ul = model.eigenfaces[l];

            for (size_t k = 0; k < M; ++k) {
                const double vlk = vl[k];
                const auto& phik = centered[k];
                for (size_t d = 0; d < D; ++d) {
                    ul[d] += vlk * phik[d];
                }
            }
            ul = math::normalize(ul);
        }
    }

    // Calculate explained variance ratios
    model.explainedVarianceRatio.resize(numComponents, 0.0);
    if (model.totalVariance > 1e-12) {
        for (int k = 0; k < numComponents; ++k) {
            model.explainedVarianceRatio[k] = model.eigenvalues[k] / model.totalVariance;
        }
    }

    return model;
}

} // namespace fer
