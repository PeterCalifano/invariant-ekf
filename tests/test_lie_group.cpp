/* ----------------------------------------------------------------------------
 * Baseline characterization: LieGroup primitives.
 *
 * These pin the canonical (upstream) closed-form behavior of the Lie-group
 * helpers. They double as a non-regression guard on the merged upstream-devel
 * Gamma_SO3 generalization.
 * -------------------------------------------------------------------------- */
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "LieGroup.h"
#include "test_helpers.hpp"

using namespace inekf;

namespace {
constexpr double kTol = 1e-9;
}

TEST_CASE("skew is antisymmetric and maps to the cross product", "[liegroup]") {
    Eigen::Vector3d v(0.3, -1.2, 2.5);
    Eigen::Matrix3d S = skew(v);
    REQUIRE((S + S.transpose()).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(kTol));

    Eigen::Vector3d u(1.0, 2.0, -0.5);
    REQUIRE((S * u - v.cross(u)).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(kTol));
}

TEST_CASE("Exp_SO3 of zero twist is identity", "[liegroup]") {
    Eigen::Matrix3d R = Exp_SO3(Eigen::Vector3d::Zero());
    REQUIRE((R - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(kTol));
}

TEST_CASE("Exp_SO3 matches a known rotation about z", "[liegroup]") {
    const double angle = 0.7;
    Eigen::Matrix3d R = Exp_SO3(Eigen::Vector3d(0, 0, angle));
    Eigen::Matrix3d expected;
    expected << std::cos(angle), -std::sin(angle), 0,
                std::sin(angle),  std::cos(angle), 0,
                0,                0,               1;
    REQUIRE((R - expected).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(kTol));

    // Valid rotation: orthonormal, det +1.
    REQUIRE((R * R.transpose() - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(kTol));
    REQUIRE(R.determinant() == Catch::Approx(1.0).margin(kTol));
}

TEST_CASE("Gamma_SO3 at zero twist equals I/m!", "[liegroup]") {
    REQUIRE((Gamma_SO3(Eigen::Vector3d::Zero(), 0) - Eigen::Matrix3d::Identity())
                .cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(kTol));
    REQUIRE((Gamma_SO3(Eigen::Vector3d::Zero(), 1) - Eigen::Matrix3d::Identity())
                .cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(kTol));
    REQUIRE((Gamma_SO3(Eigen::Vector3d::Zero(), 2) - 0.5 * Eigen::Matrix3d::Identity())
                .cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(kTol));
    REQUIRE((Gamma_SO3(Eigen::Vector3d::Zero(), 3) - (1.0 / 6.0) * Eigen::Matrix3d::Identity())
                .cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(kTol));
}

TEST_CASE("Gamma_SO3 m=0 equals Exp_SO3; Jacobian helpers are consistent", "[liegroup]") {
    Eigen::Vector3d w(0.2, -0.4, 0.9);
    REQUIRE((Gamma_SO3(w, 0) - Exp_SO3(w)).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(kTol));
    REQUIRE((LeftJacobian_SO3(w) - Gamma_SO3(w, 1)).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(kTol));

    // Right Jacobian identity: J_r(w) = J_l(-w).
    REQUIRE((RightJacobian_SO3(w) - LeftJacobian_SO3(-w)).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(kTol));

    // SO(3) identity: J_l(w) = Exp(w) * J_r(w).
    REQUIRE((LeftJacobian_SO3(w) - Exp_SO3(w) * RightJacobian_SO3(w)).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(1e-8));
}

TEST_CASE("Exp_SEK3 of zero is the 5x5 identity", "[liegroup]") {
    Eigen::VectorXd v = Eigen::VectorXd::Zero(9);
    Eigen::MatrixXd X = Exp_SEK3(v);
    REQUIRE(X.rows() == 5);
    REQUIRE(X.cols() == 5);
    REQUIRE((X - Eigen::MatrixXd::Identity(5, 5)).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(kTol));
}

TEST_CASE("Exp_SEK3 places rotation and translation blocks correctly", "[liegroup]") {
    // First 3 entries are the rotation twist; remaining entries are stacked
    // translation columns mapped through the left Jacobian.
    Eigen::VectorXd v(9);
    v << 0, 0, 0.5,   1.0, 2.0, 3.0,   -1.0, 0.5, 0.25;
    Eigen::MatrixXd X = Exp_SEK3(v);

    Eigen::Matrix3d R_expected = Exp_SO3(v.segment<3>(0));
    REQUIRE((X.block<3, 3>(0, 0) - R_expected).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(kTol));

    Eigen::Matrix3d Jl = LeftJacobian_SO3(v.segment<3>(0));
    REQUIRE((X.block<3, 1>(0, 3) - Jl * v.segment<3>(3)).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(kTol));
    REQUIRE((X.block<3, 1>(0, 4) - Jl * v.segment<3>(6)).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(kTol));
}

TEST_CASE("Adjoint_SEK3 of identity is the 9x9 identity", "[liegroup]") {
    Eigen::MatrixXd X = Eigen::MatrixXd::Identity(5, 5);
    Eigen::MatrixXd Adj = Adjoint_SEK3(X);
    REQUIRE(Adj.rows() == 9);
    REQUIRE(Adj.cols() == 9);
    REQUIRE((Adj - Eigen::MatrixXd::Identity(9, 9)).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(kTol));
}

TEST_CASE("Adjoint_SEK3 rotation block and cross-coupling are correct", "[liegroup]") {
    Eigen::MatrixXd X = Eigen::MatrixXd::Identity(5, 5);
    Eigen::Matrix3d R = Exp_SO3(Eigen::Vector3d(0.1, -0.2, 0.3));
    Eigen::Vector3d v(1.0, 2.0, 3.0);
    Eigen::Vector3d p(-0.5, 0.4, 0.9);
    X.block<3, 3>(0, 0) = R;
    X.block<3, 1>(0, 3) = v;
    X.block<3, 1>(0, 4) = p;

    Eigen::MatrixXd Adj = Adjoint_SEK3(X);
    // Diagonal rotation blocks.
    REQUIRE((Adj.block<3, 3>(0, 0) - R).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(kTol));
    REQUIRE((Adj.block<3, 3>(3, 3) - R).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(kTol));
    REQUIRE((Adj.block<3, 3>(6, 6) - R).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(kTol));
    // Off-diagonal coupling blocks: skew(column) * R.
    REQUIRE((Adj.block<3, 3>(3, 0) - skew(v) * R).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(kTol));
    REQUIRE((Adj.block<3, 3>(6, 0) - skew(p) * R).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(kTol));
}
