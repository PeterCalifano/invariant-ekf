/* ----------------------------------------------------------------------------
 * Baseline characterization: RobotState construction, getters, dimensions.
 * -------------------------------------------------------------------------- */
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "RobotState.h"
#include "LieGroup.h"
#include "test_helpers.hpp"

using namespace inekf;

namespace {
constexpr double kTol = 1e-12;
}

TEST_CASE("Default RobotState has the expected dimensions", "[robotstate]") {
    RobotState s;
    REQUIRE(s.dimX() == 5);
    REQUIRE(s.dimTheta() == 6);
    REQUIRE(s.dimP() == 15);
    REQUIRE(s.getStateType() == StateType::WorldCentric);
    REQUIRE((s.getX() - Eigen::MatrixXd::Identity(5, 5)).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(kTol));
    REQUIRE((s.getP() - Eigen::MatrixXd::Identity(15, 15)).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(kTol));
}

TEST_CASE("RobotState getters return the components set on X/Theta", "[robotstate]") {
    RobotState s;
    Eigen::Matrix3d R = Exp_SO3(Eigen::Vector3d(0.1, 0.2, -0.3));
    Eigen::Vector3d v(1.0, -2.0, 3.0);
    Eigen::Vector3d p(0.5, 0.25, -0.75);
    Eigen::Vector3d bg(0.01, -0.02, 0.03);
    Eigen::Vector3d ba(-0.04, 0.05, -0.06);
    s.setRotation(R);
    s.setVelocity(v);
    s.setPosition(p);
    s.setGyroscopeBias(bg);
    s.setAccelerometerBias(ba);

    REQUIRE((s.getRotation() - R).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(kTol));
    REQUIRE((s.getVelocity() - v).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(kTol));
    REQUIRE((s.getPosition() - p).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(kTol));
    REQUIRE((s.getGyroscopeBias() - bg).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(kTol));
    REQUIRE((s.getAccelerometerBias() - ba).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(kTol));
}

TEST_CASE("WorldCentric world accessors equal the raw accessors", "[robotstate]") {
    RobotState s;
    Eigen::Matrix3d R = Exp_SO3(Eigen::Vector3d(0.2, -0.1, 0.4));
    Eigen::Vector3d v(0.3, 0.6, -0.9);
    Eigen::Vector3d p(1.1, -2.2, 3.3);
    s.setRotation(R);
    s.setVelocity(v);
    s.setPosition(p);

    REQUIRE((s.getWorldRotation() - s.getRotation()).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(kTol));
    REQUIRE((s.getWorldVelocity() - s.getVelocity()).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(kTol));
    REQUIRE((s.getWorldPosition() - s.getPosition()).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(kTol));
}

TEST_CASE("Xinv is the SE_K(3) inverse of X", "[robotstate]") {
    RobotState s;
    Eigen::Matrix3d R = Exp_SO3(Eigen::Vector3d(0.5, -0.25, 0.1));
    Eigen::Vector3d v(2.0, -1.0, 0.5);
    Eigen::Vector3d p(-0.3, 0.7, 1.2);
    s.setRotation(R);
    s.setVelocity(v);
    s.setPosition(p);

    Eigen::MatrixXd X = s.getX();
    Eigen::MatrixXd Xinv = s.Xinv();
    REQUIRE((X * Xinv - Eigen::MatrixXd::Identity(5, 5)).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(1e-10));
}
