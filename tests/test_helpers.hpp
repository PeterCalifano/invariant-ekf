/* ----------------------------------------------------------------------------
 * Shared helpers for the inekf Catch2 test suite.
 * -------------------------------------------------------------------------- */
#ifndef INEKF_TEST_HELPERS_H
#define INEKF_TEST_HELPERS_H

#include <Eigen/Dense>
#include <cmath>

#include "InEKF.h"

namespace inekf_test {

// True if M equals its transpose within the absolute tolerance.
inline bool isSymmetric(const Eigen::MatrixXd& M, double tol = 1e-9) {
    if (M.rows() != M.cols()) return false;
    return (M - M.transpose()).cwiseAbs().maxCoeff() <= tol;
}

// True if the symmetric part of M is positive semidefinite within -tol.
inline bool isPSD(const Eigen::MatrixXd& M, double tol = 1e-8) {
    Eigen::MatrixXd S = 0.5 * (M + M.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(S);
    return es.eigenvalues().minCoeff() >= -tol;
}

// True if M is positive definite (smallest eigenvalue strictly positive).
inline bool isPD(const Eigen::MatrixXd& M, double tol = 1e-10) {
    Eigen::MatrixXd S = 0.5 * (M + M.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(S);
    return es.eigenvalues().minCoeff() > tol;
}

// Build a 6x6 kinematics covariance whose translation block (lower-right 3x3)
// is an isotropic position covariance with the given std; rotation block large.
inline Eigen::Matrix<double, 6, 6> kinematicsCovariance(double position_std) {
    Eigen::Matrix<double, 6, 6> cov = Eigen::Matrix<double, 6, 6>::Identity();
    cov.block<3, 3>(0, 0) = 1e4 * Eigen::Matrix3d::Identity();   // orientation: effectively unobserved
    cov.block<3, 3>(3, 3) = position_std * position_std * Eigen::Matrix3d::Identity();
    return cov;
}

// Build a 4x4 relative pose from a translation (identity rotation).
inline Eigen::Matrix4d poseFromTranslation(const Eigen::Vector3d& p) {
    Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
    pose.block<3, 1>(0, 3) = p;
    return pose;
}

// A canonical filter with a non-trivial-but-finite covariance, used by the
// kinematics / correction characterization tests. Exercise WorldCentric +
// RightInvariant here; the library's default error coordinates are LeftInvariant.
inline inekf::InEKF makeCanonicalFilter() {
    inekf::RobotState state;  // identity X (5x5), zero Theta, identity P (15x15)
    inekf::NoiseParams params;
    return inekf::InEKF(state, params, inekf::ErrorType::RightInvariant);
}

}  // namespace inekf_test

#endif  // INEKF_TEST_HELPERS_H
