#include <catch2/catch_test_macros.hpp>
#include <unsupported/Eigen/MatrixFunctions>

#include "InEKF.h"
#include "test_helpers.hpp"

namespace {
Eigen::Matrix3d gammaReference(const Eigen::Vector3d& w, int m) {
    const Eigen::Matrix3d W = inekf::skew(w);
    double coefficient = 1.0;
    for (int i = 2; i <= m; ++i) coefficient /= i;
    Eigen::Matrix3d term = coefficient * Eigen::Matrix3d::Identity();
    Eigen::Matrix3d result = term;
    for (int n = 1; n <= 80; ++n) {
        term = (term * W / (n + m)).eval();
        result += term;
    }
    return result;
}
}

TEST_CASE("SO3 integrals agree with their power series near zero", "[numerics][liegroup]") {
    for (double angle : {0.0, 1e-12, 1e-9, 1e-7, 1e-5, 1e-3, 0.1, 0.49, 0.51, 1.0}) {
        const Eigen::Vector3d w = angle * Eigen::Vector3d(1, -2, 3).normalized();
        for (int m = 0; m <= 4; ++m) {
            INFO("angle=" << angle << " m=" << m);
            REQUIRE((inekf::Gamma_SO3(w, m) - gammaReference(w, m)).norm() < 2e-13);
        }
    }
}

TEST_CASE("Propagation matches the exponential of the continuous left error dynamics",
          "[numerics][propagate]") {
    const Eigen::Vector3d a(0.7, -0.4, 9.81);
    const Eigen::Vector3d axis = Eigen::Vector3d(1, -2, 3).normalized();
    for (double dt : {0.001, 0.01, 0.1}) {
        for (double angle : {0.0, 1e-12, 1e-8, 1e-5, 0.001, 0.1, 0.49, 0.51, 1.0}) {
            INFO("dt=" << dt << " angle=" << angle);
            const Eigen::Vector3d w = axis * (angle / dt);
            Eigen::MatrixXd A = Eigen::MatrixXd::Zero(15, 15);
            A.block<3, 3>(0, 0) = -inekf::skew(w);
            A.block<3, 3>(3, 0) = -inekf::skew(a);
            A.block<3, 3>(3, 3) = -inekf::skew(w);
            A.block<3, 3>(6, 3).setIdentity();
            A.block<3, 3>(6, 6) = -inekf::skew(w);
            A.block<3, 3>(0, 9) = -Eigen::Matrix3d::Identity();
            A.block<3, 3>(3, 12) = -Eigen::Matrix3d::Identity();
            const Eigen::MatrixXd Phi = (A * dt).exp();
            inekf::NoiseParams noise;
            noise.setGyroscopeNoise(0.0);
            noise.setAccelerometerNoise(0.0);
            noise.setGyroscopeBiasNoise(0.0);
            noise.setAccelerometerBiasNoise(0.0);
            const Eigen::MatrixXd P0 = Eigen::VectorXd::LinSpaced(15, 0.1, 1.5).asDiagonal();
            inekf::RobotState initial;
            initial.setP(P0);
            inekf::InEKF filter(initial, noise, inekf::ErrorType::LeftInvariant);
            Eigen::Matrix<double, 6, 1> imu;
            imu << w, a;
            filter.Propagate(imu, dt);
            REQUIRE((filter.getState().getP() - Phi * P0 * Phi.transpose()).norm() < 2e-11);
        }
    }
}

TEST_CASE("Correlated contact correction matches an independent dense Kalman update",
          "[numerics][kinematics]") {
    inekf::RobotState initial;
    const Eigen::Matrix3d R = inekf::Exp_SO3(Eigen::Vector3d(0.3, -0.5, 0.2));
    initial.setRotation(R);
    inekf::InEKF filter(initial, inekf::NoiseParams(), inekf::ErrorType::RightInvariant);
    filter.setContacts({{2, true}, {7, true}});
    inekf::vectorKinematics kin;
    kin.emplace_back(2, inekf_test::poseFromTranslation({0.1, 0.1, -0.5}),
                     inekf_test::kinematicsCovariance(0.05));
    kin.emplace_back(7, inekf_test::poseFromTranslation({0.1, -0.1, -0.5}),
                     inekf_test::kinematicsCovariance(0.05));
    filter.CorrectKinematics(kin);
    const inekf::RobotState prior = filter.getState();
    Eigen::Matrix3d C;
    C << 0.0003, 0.0001, -0.0002, 0.00005, 0.0004, 0.0, 0.0, -0.0001, 0.0002;
    Eigen::MatrixXd N = Eigen::MatrixXd::Zero(6, 6);
    N.topLeftCorner<3, 3>() = R * kin[0].covariance.bottomRightCorner<3, 3>() * R.transpose();
    N.bottomRightCorner<3, 3>() = R * kin[1].covariance.bottomRightCorner<3, 3>() * R.transpose();
    N.topRightCorner<3, 3>() = R * C * R.transpose();
    N.bottomLeftCorner<3, 3>() = N.topRightCorner<3, 3>().transpose();
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(6, prior.dimP());
    H.block<3, 3>(0, 6) = -Eigen::Matrix3d::Identity();
    H.block<3, 3>(3, 6) = -Eigen::Matrix3d::Identity();
    H.block<3, 3>(0, 9).setIdentity();
    H.block<3, 3>(3, 12).setIdentity();
    const Eigen::MatrixXd P = prior.getP();
    const Eigen::MatrixXd K = P * H.transpose() * (H * P * H.transpose() + N).inverse();
    const Eigen::MatrixXd IKH = Eigen::MatrixXd::Identity(P.rows(), P.cols()) - K * H;
    const Eigen::MatrixXd expected = IKH * P * IKH.transpose() + K * N * K.transpose();
    kin[0].pose(0, 3) += 0.01;
    kin[1].pose(1, 3) -= 0.02;
    filter.CorrectKinematics(kin, {{{2, 7}, C}});
    REQUIRE((filter.getKalmanGain() - K).norm() < 1e-10);
    REQUIRE((filter.getState().getP() - expected).norm() < 1e-10);
    const Eigen::VectorXd delta = K * filter.getInnovation();
    const Eigen::MatrixXd X = inekf::Exp_SEK3(delta.head(delta.rows() - 6)) * prior.getX();
    REQUIRE((filter.getState().getX() - X).norm() < 1e-10);
}

TEST_CASE("SEK3 exponential retains tiny rotations and translations", "[numerics][liegroup]") {
    for (double angle : {1e-12, 1e-9, 1e-5, 0.499999, 0.500001}) {
        const Eigen::Vector3d w = angle * Eigen::Vector3d(1, -2, 3).normalized();
        Eigen::VectorXd v(9);
        v << w, 1.0, -2.0, 3.0, -0.1, 0.5, 0.2;
        const Eigen::MatrixXd X = inekf::Exp_SEK3(v);
        REQUIRE((X.topLeftCorner<3, 3>() - gammaReference(w, 0)).norm() < 2e-14);
        REQUIRE((X.block<3, 1>(0, 3) - gammaReference(w, 1) * v.segment<3>(3)).norm() < 2e-14);
        REQUIRE((X.block<3, 1>(0, 4) - gammaReference(w, 1) * v.segment<3>(6)).norm() < 2e-14);
    }
}

TEST_CASE("Propagation agrees across invariant coordinates at nonidentity poses",
          "[numerics][propagate]") {
    inekf::NoiseParams noise;
    noise.setGyroscopeNoise(0.0);
    noise.setAccelerometerNoise(0.0);
    noise.setGyroscopeBiasNoise(0.0);
    noise.setAccelerometerBiasNoise(0.0);
    for (double angle : {0.0, 1e-8, 0.499999, 0.500001, 1.0}) {
        inekf::RobotState right;
        right.setRotation(inekf::Exp_SO3({0.3, -0.2, 0.4}));
        right.setVelocity({0.1, -0.5, 0.8});
        right.setPosition({1, -2, 0.5});
        Eigen::MatrixXd transform = Eigen::MatrixXd::Identity(15, 15);
        transform.topLeftCorner(9, 9) = inekf::Adjoint_SEK3(right.Xinv());
        inekf::RobotState left = right;
        left.setP(transform * right.getP() * transform.transpose());
        inekf::InEKF fr(right, noise, inekf::ErrorType::RightInvariant);
        inekf::InEKF fl(left, noise, inekf::ErrorType::LeftInvariant);
        Eigen::Matrix<double, 6, 1> imu;
        imu << angle / 0.01, 0, 0, 0.1, -0.2, 9.81;
        fr.Propagate(imu, 0.01);
        fl.Propagate(imu, 0.01);
        transform.topLeftCorner(9, 9) = inekf::Adjoint_SEK3(fl.getState().getX());
        REQUIRE((fr.getState().getX() - fl.getState().getX()).norm() < 1e-12);
        REQUIRE((fr.getState().getP() - transform * fl.getState().getP() * transform.transpose()).norm()
                < 1e-10);
    }
}
