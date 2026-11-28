/* ----------------------------------------------------------------------------
 * Baseline characterization: InEKF::Propagate.
 *
 * Pins the gravity convention, first-order mean integration, and the
 * symmetric-PSD covariance propagation for a single IMU step.
 * -------------------------------------------------------------------------- */
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "InEKF.h"
#include "LieGroup.h"
#include "test_helpers.hpp"

using namespace inekf;
using inekf_test::isSymmetric;
using inekf_test::isPSD;

namespace {
constexpr double kGravity = 9.81;  // matches the hard-coded g_ in InEKF.cpp
}

TEST_CASE("Propagate with zero IMU integrates gravity (free fall)", "[propagate]") {
    InEKF filter = inekf_test::makeCanonicalFilter();
    const double dt = 0.01;
    Eigen::Matrix<double, 6, 1> imu = Eigen::Matrix<double, 6, 1>::Zero();
    filter.Propagate(imu, dt);

    RobotState s = filter.getState();
    // Rotation unchanged.
    REQUIRE((s.getRotation() - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(1e-12));
    // Velocity gains g*dt along -z.
    Eigen::Vector3d v_expected(0, 0, -kGravity * dt);
    REQUIRE((s.getVelocity() - v_expected).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(1e-12));
    // Position gains 0.5*g*dt^2 along -z.
    Eigen::Vector3d p_expected(0, 0, -0.5 * kGravity * dt * dt);
    REQUIRE((s.getPosition() - p_expected).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(1e-12));
}

TEST_CASE("Propagate with pure angular velocity rotates the orientation", "[propagate]") {
    InEKF filter = inekf_test::makeCanonicalFilter();
    const double dt = 0.01;
    const double wz = 1.5;
    Eigen::Matrix<double, 6, 1> imu = Eigen::Matrix<double, 6, 1>::Zero();
    imu(2) = wz;  // gyro z
    filter.Propagate(imu, dt);

    RobotState s = filter.getState();
    Eigen::Matrix3d R_expected = Exp_SO3(Eigen::Vector3d(0, 0, wz * dt));
    REQUIRE((s.getRotation() - R_expected).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(1e-12));
}

TEST_CASE("Propagate keeps covariance symmetric, PSD, and growing", "[propagate]") {
    InEKF filter = inekf_test::makeCanonicalFilter();
    Eigen::MatrixXd P0 = filter.getState().getP();
    const double dt = 0.01;
    Eigen::Matrix<double, 6, 1> imu = Eigen::Matrix<double, 6, 1>::Zero();
    imu << 0.05, -0.02, 0.1, 0.0, 0.0, 0.0;  // small motion
    filter.Propagate(imu, dt);

    Eigen::MatrixXd P1 = filter.getState().getP();
    REQUIRE(P1.rows() == P0.rows());
    REQUIRE(isSymmetric(P1));
    REQUIRE(isPSD(P1));
    // Process noise was injected, so total uncertainty must not shrink.
    REQUIRE(P1.trace() >= P0.trace());
}
