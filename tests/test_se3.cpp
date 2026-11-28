#include <catch2/catch_test_macros.hpp>
#include <unsupported/Eigen/MatrixFunctions>

#include "LieGroup.h"

using namespace inekf;

namespace {
Eigen::Matrix4d hat(const Vector6d& xi) {
    Eigen::Matrix4d result = Eigen::Matrix4d::Zero();
    result.topLeftCorner<3,3>() = skew(xi.tail<3>());
    result.topRightCorner<3,1>() = xi.head<3>();
    return result;
}
}

TEST_CASE("SE3 exponential and logarithm match a matrix exponential reference", "[se3][math]") {
    for (double angle : {0.0,1e-12,1e-8,1e-4,0.499999,0.500001,1.0,2.8,3.141590}) {
        Vector6d xi;
        xi << 1.2,-0.7,0.4, angle*Eigen::Vector3d(1,-2,3).normalized();
        const Eigen::Matrix4d expected = hat(xi).exp();
        REQUIRE((Exp_SE3(xi)-expected).norm()<2e-13);
        REQUIRE((Log_SE3(expected)-xi).norm()<3e-12);
        REQUIRE((Inverse_SE3(expected)*expected-Eigen::Matrix4d::Identity()).norm()<2e-13);
    }
}

TEST_CASE("SE3 adjoint agrees with conjugation of the matrix Lie algebra", "[se3][math]") {
    Vector6d xi, epsilon;
    xi << 1,-2,0.3, 0.4,-0.2,0.7;
    epsilon << 0.2,0.1,-0.3, -0.1,0.5,0.4;
    const Eigen::Matrix4d T = hat(xi).exp();
    REQUIRE((T*hat(epsilon)*T.inverse()-hat(Adjoint_SE3(T)*epsilon)).norm()<1e-12);
}

TEST_CASE("SE3 right Jacobian matches Frechet derivatives of the matrix exponential", "[se3][math]") {
    for (double angle : {0.0,1e-9,0.1,0.499999,0.500001,1.7,3.141590}) {
        Vector6d xi;
        xi << 1.2,-0.7,0.4, angle*Eigen::Vector3d(1,-2,3).normalized();
        Matrix6d expected;
        const Eigen::Matrix4d T = hat(xi).exp();
        for (int j=0; j<6; ++j) {
            Vector6d direction = Vector6d::Zero();
            direction[j] = 1.0;
            Eigen::Matrix<double,8,8> block = Eigen::Matrix<double,8,8>::Zero();
            block.topLeftCorner<4,4>() = hat(xi);
            block.bottomRightCorner<4,4>() = hat(xi);
            block.topRightCorner<4,4>() = hat(direction);
            const Eigen::Matrix<double,8,8> exponential = block.exp();
            const Eigen::Matrix4d body_derivative = T.inverse()*exponential.topRightCorner<4,4>();
            expected.col(j).head<3>() = body_derivative.topRightCorner<3,1>();
            expected.col(j).tail<3>() << body_derivative(2,1),body_derivative(0,2),body_derivative(1,0);
        }
        INFO("rotation=" << angle);
        REQUIRE((RightJacobian_SE3(xi)-expected).norm()<3e-12);
        REQUIRE((RightJacobianInverse_SE3(xi)*expected-Matrix6d::Identity()).norm()<4e-12);
    }
}

TEST_CASE("SE3 log derivative matches finite differences of right-local noise", "[se3][math]") {
    for (double angle : {0.0,1e-9,0.1,0.6,2.8}) {
        Vector6d xi;
        xi << 1.2,-0.7,0.4, angle*Eigen::Vector3d(1,-2,3).normalized();
        const Eigen::Matrix4d T = hat(xi).exp();
        Matrix6d numerical;
        constexpr double step = 1e-6;
        for (int j=0; j<6; ++j) {
            Vector6d epsilon = Vector6d::Zero();
            epsilon[j] = step;
            numerical.col(j) = (Log_SE3(T*hat(epsilon).exp())-Log_SE3(T*hat(-epsilon).exp()))/(2*step);
        }
        REQUIRE((RightJacobianInverse_SE3(xi)-numerical).norm()<2e-9);
    }
}

TEST_CASE("SE3 rejects invalid transforms and the pi logarithm branch", "[se3][math]") {
    Eigen::Matrix4d invalid = Eigen::Matrix4d::Identity();
    invalid(0,0) = 2.0;
    REQUIRE_THROWS_AS(Log_SE3(invalid),std::invalid_argument);
    Vector6d xi = Vector6d::Zero();
    xi[4] = std::acos(-1.0)-1e-9;
    REQUIRE_THROWS_AS(Log_SE3(hat(xi).exp()),std::invalid_argument);
}
