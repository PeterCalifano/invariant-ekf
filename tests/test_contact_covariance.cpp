#include <catch2/catch_test_macros.hpp>

#include "test_helpers.hpp"

using namespace inekf;
using namespace inekf_test;
using CrossCovariances = std::map<std::pair<int, int>, Eigen::Matrix3d>;

TEST_CASE("New contacts retain shared FK noise at initialization", "[kinematics][correlated]") {
    RobotState initial;
    const Eigen::Matrix3d R = Exp_SO3(Eigen::Vector3d(0.4, -0.2, 0.1));
    initial.setRotation(R);
    const Eigen::Matrix3d C = (Eigen::Matrix3d() << 0.0004, 0.0001, 0.0,
                              -0.0002, 0.0005, 0.0001, 0.0001, 0.0, 0.0003).finished();
    for (ErrorType type : {ErrorType::RightInvariant, ErrorType::LeftInvariant}) {
        InEKF filter(initial, NoiseParams(), type);
        filter.setContacts({{3, true}, {8, true}});
        vectorKinematics kin;
        kin.emplace_back(3, poseFromTranslation({0.1, 0.05, -0.5}), kinematicsCovariance(0.05));
        kin.emplace_back(8, poseFromTranslation({0.2, -0.05, -0.5}), kinematicsCovariance(0.05));
        filter.CorrectKinematics(kin, {{{3, 8}, C}});
        Eigen::MatrixXd F = Eigen::MatrixXd::Zero(6, 15);
        F.block<3, 3>(0, 6).setIdentity();
        F.block<3, 3>(3, 6).setIdentity();
        Eigen::Matrix3d G = R;
        if (type == ErrorType::LeftInvariant) {
            G.setIdentity();
            F.block<3, 3>(0, 0) = skew(-kin[0].pose.block<3, 1>(0, 3));
            F.block<3, 3>(3, 0) = skew(-kin[1].pose.block<3, 1>(0, 3));
        }
        const Eigen::Matrix3d expected = (F * initial.getP() * F.transpose()).block<3, 3>(0, 3)
                                         + G * C * G.transpose();
        REQUIRE((filter.getState().getP().block<3, 3>(9, 12) - expected).norm() < 1e-12);
        REQUIRE(isPSD(filter.getState().getP()));
    }
}

TEST_CASE("Four encoder-correlated foot corners remain a valid joint measurement",
          "[kinematics][correlated]") {
    InEKF filter = makeCanonicalFilter();
    vectorKinematics kin;
    std::vector<Eigen::Matrix<double, 3, 6>> jacobians;
    CrossCovariances cross;
    const Eigen::Matrix<double, 6, 6> encoder_covariance =
        (Eigen::Matrix<double, 6, 1>() << 0.002, 0.003, 0.004, 0.01, 0.02, 0.03).finished().asDiagonal();
    for (int i = 0; i < 4; ++i) {
        const Eigen::Vector3d point(0.1 * (i % 2), 0.1 * (i / 2), -0.5);
        Eigen::Matrix<double, 3, 6> J;
        J.leftCols<3>().setIdentity();
        J.rightCols<3>() = -skew(point);
        jacobians.push_back(J);
        Eigen::Matrix<double, 6, 6> covariance = Eigen::Matrix<double, 6, 6>::Zero();
        covariance.bottomRightCorner<3, 3>() = J * encoder_covariance * J.transpose()
                                              + 1e-6 * Eigen::Matrix3d::Identity();
        kin.emplace_back(i, poseFromTranslation(point), covariance);
        filter.setContacts({{i, true}});
        for (int j = 0; j < i; ++j) cross[{i, j}] = J * encoder_covariance * jacobians[j].transpose();
    }
    filter.CorrectKinematics(kin, cross);
    for (int i = 0; i < 10; ++i) filter.CorrectKinematics(kin, cross);
    REQUIRE(filter.getState().dimP() == 27);
    REQUIRE(filter.getState().getP().allFinite());
    REQUIRE(isSymmetric(filter.getState().getP()));
    REQUIRE(isPSD(filter.getState().getP()));
}

TEST_CASE("Nonsymmetric cross blocks transpose when their pair key is reversed",
          "[kinematics][correlated]") {
    InEKF forward = makeCanonicalFilter(), reverse = makeCanonicalFilter();
    vectorKinematics kin;
    kin.emplace_back(1, poseFromTranslation({0.1, 0.1, -0.5}), kinematicsCovariance(0.05));
    kin.emplace_back(2, poseFromTranslation({0.1, -0.1, -0.5}), kinematicsCovariance(0.05));
    Eigen::Matrix3d C;
    C << 0.0004, 0.0002, 0, -0.0001, 0.0003, 0.0001, 0.0002, 0, 0.0005;
    for (auto* f : {&forward, &reverse}) f->setContacts({{1, true}, {2, true}});
    forward.CorrectKinematics(kin, {{{1, 2}, C}});
    reverse.CorrectKinematics(kin, {{{2, 1}, C.transpose()}});
    kin[0].pose(0, 3) += 0.02;
    forward.CorrectKinematics(kin, {{{1, 2}, C}});
    reverse.CorrectKinematics(kin, {{{2, 1}, C.transpose()}});
    REQUIRE((forward.getState().getP() - reverse.getState().getP()).norm() < 1e-12);
    REQUIRE((forward.getState().getX() - reverse.getState().getX()).norm() < 1e-12);
}

TEST_CASE("Mixed contact correction and augmentation matches Gaussian conditioning",
          "[kinematics][correlated][numerics]") {
    RobotState initial;
    initial.setRotation(Exp_SO3(Eigen::Vector3d(0.3, -0.2, 0.4)));
    InEKF filter(initial, NoiseParams(), ErrorType::RightInvariant);
    filter.setContacts({{2, true}});
    vectorKinematics kin;
    kin.emplace_back(2, poseFromTranslation({0.1, 0.1, -0.5}), kinematicsCovariance(0.05));
    filter.CorrectKinematics(kin);
    const RobotState prior = filter.getState();
    const Eigen::MatrixXd P = prior.getP();
    const Eigen::Matrix3d R = prior.getRotation();
    kin[0].pose(0, 3) += 0.02;
    kin.emplace_back(7, poseFromTranslation({0.2, -0.1, -0.5}), kinematicsCovariance(0.06));
    const Eigen::Matrix3d C = (Eigen::Matrix3d() << 0.0006, 0.0001, -0.0002,
                              0.0, 0.0005, 0.0001, 0.0002, 0.0, 0.0004).finished();
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, P.cols());
    H.block<3, 3>(0, 6) = -Eigen::Matrix3d::Identity();
    H.block<3, 3>(0, 9).setIdentity();
    Eigen::MatrixXd F = Eigen::MatrixXd::Zero(3, P.cols());
    F.block<3, 3>(0, 6).setIdentity();
    const Eigen::Matrix3d old_noise = R * kin[0].covariance.bottomRightCorner<3, 3>() * R.transpose();
    const Eigen::Matrix3d new_noise = R * kin[1].covariance.bottomRightCorner<3, 3>() * R.transpose();
    const Eigen::Matrix3d shared = R * C * R.transpose();
    Eigen::MatrixXd joint = Eigen::MatrixXd::Zero(P.rows() + 3, P.cols() + 3);
    joint.topLeftCorner(P.rows(), P.cols()) = P;
    joint.topRightCorner(P.rows(), 3) = P * F.transpose();
    joint.bottomLeftCorner(3, P.cols()) = F * P;
    joint.bottomRightCorner<3, 3>() = F * P * F.transpose() + new_noise;
    Eigen::MatrixXd joint_observation(P.rows() + 3, 3);
    joint_observation.topRows(P.rows()) = P * H.transpose();
    joint_observation.bottomRows(3) = F * P * H.transpose() - shared.transpose();
    const Eigen::Matrix3d S = H * P * H.transpose() + old_noise;
    const Eigen::MatrixXd gain = joint_observation * S.inverse();
    const Eigen::MatrixXd expected = joint - gain * joint_observation.transpose();
    const Eigen::Vector3d Z = R * Eigen::Vector3d(0.02, 0, 0);
    const Eigen::Vector3d expected_position = prior.getPosition() + R * kin[1].pose.block<3, 1>(0, 3)
                                             + gain.bottomRows(3) * Z;
    filter.setContacts({{7, true}});
    filter.CorrectKinematics(kin, {{{2, 7}, C}});
    const Eigen::MatrixXd actual = filter.getState().getP();
    // Reference order: [old group, old biases, new contact]. Library order:
    // [old group, new contact, old biases].
    const int group = P.rows() - 6;
    for (int i = 0; i < actual.rows(); ++i) {
        const int ri = i < group ? i : (i < group + 3 ? P.rows() + i - group : i - 3);
        for (int j = 0; j < actual.cols(); ++j) {
            const int rj = j < group ? j : (j < group + 3 ? P.cols() + j - group : j - 3);
            REQUIRE(std::abs(actual(i, j) - expected(ri, rj)) < 1e-11);
        }
    }
    REQUIRE((filter.getState().getVector(6) - expected_position).norm() < 1e-11);
    REQUIRE(isPSD(actual));
}

TEST_CASE("Mixed correlated contacts agree across invariant error coordinates",
          "[kinematics][correlated]") {
    RobotState right;
    right.setRotation(Exp_SO3(Eigen::Vector3d(0.3, -0.2, 0.4)));
    right.setPosition({1, -2, 0.3});
    const Eigen::MatrixXd inverse_adjoint = Adjoint_SEK3(right.Xinv());
    Eigen::MatrixXd transform = Eigen::MatrixXd::Identity(15, 15);
    transform.topLeftCorner(9, 9) = inverse_adjoint;
    RobotState left = right;
    left.setP(transform * right.getP() * transform.transpose());
    InEKF fr(right, NoiseParams(), ErrorType::RightInvariant);
    InEKF fl(left, NoiseParams(), ErrorType::LeftInvariant);
    vectorKinematics kin;
    kin.emplace_back(1, poseFromTranslation({0.1, 0.1, -0.5}), kinematicsCovariance(0.05));
    for (auto* f : {&fr, &fl}) {
        f->setContacts({{1, true}});
        f->CorrectKinematics(kin);
        Eigen::Matrix<double, 6, 1> imu;
        imu << 0.2, -0.1, 0.3, 0.1, 0.2, 9.81;
        f->Propagate(imu, 0.01);
    }
    kin[0].pose(0, 3) += 0.02;
    kin.emplace_back(4, poseFromTranslation({0.1, -0.1, -0.5}), kinematicsCovariance(0.05));
    for (auto* f : {&fr, &fl}) {
        f->setContacts({{4, true}});
        f->CorrectKinematics(kin, {{{1, 4}, 0.001 * Eigen::Matrix3d::Identity()}});
    }
    const RobotState sr = fr.getState(), sl = fl.getState();
    transform = Eigen::MatrixXd::Identity(sr.dimP(), sr.dimP());
    transform.topLeftCorner(sr.dimP() - 6, sr.dimP() - 6) = Adjoint_SEK3(sl.getX());
    REQUIRE((sr.getP() - transform * sl.getP() * transform.transpose()).norm() < 1e-10);
    REQUIRE((sr.getX() - sl.getX()).norm() < 1e-12);
}

TEST_CASE("Conflicting cross covariance keys fail before state mutation", "[kinematics][correlated]") {
    InEKF filter = makeCanonicalFilter();
    filter.setContacts({{1, true}, {2, true}});
    vectorKinematics kin;
    kin.emplace_back(1, poseFromTranslation({0.1, 0.1, -0.5}), kinematicsCovariance(0.05));
    kin.emplace_back(2, poseFromTranslation({0.1, -0.1, -0.5}), kinematicsCovariance(0.05));
    CrossCovariances cross{{{1, 2}, 0.001 * Eigen::Matrix3d::Identity()},
                          {{2, 1}, 0.002 * Eigen::Matrix3d::Identity()}};
    REQUIRE_THROWS_AS(filter.CorrectKinematics(kin, cross), std::invalid_argument);
    REQUIRE(filter.getEstimatedContactPositions().empty());
    REQUIRE(filter.getState().dimX() == 5);
}

TEST_CASE("Singular innovation covariance is rejected without changing the estimate",
          "[numerics][kinematics]") {
    RobotState state;
    state.setP(Eigen::MatrixXd::Zero(15, 15));
    InEKF filter(state, NoiseParams());
    filter.setContacts({{1, true}});
    vectorKinematics kin;
    kin.emplace_back(1, poseFromTranslation({0.1, 0.1, -0.5}), kinematicsCovariance(0.0));
    filter.CorrectKinematics(kin);
    const RobotState prior = filter.getState();
    REQUIRE_THROWS_AS(filter.CorrectKinematics(kin), std::runtime_error);
    REQUIRE((filter.getState().getX() - prior.getX()).norm() == 0.0);
    REQUIRE((filter.getState().getP() - prior.getP()).norm() == 0.0);
}

TEST_CASE("Removing several interleaved contacts preserves retained covariance exactly",
          "[kinematics][landmarks]") {
    InEKF filter = makeCanonicalFilter();
    vectorKinematics kin;
    for (int id : {1, 2, 3, 4}) {
        filter.setContacts({{id, true}});
        vectorKinematics one;
        one.emplace_back(id, poseFromTranslation({0.1 * id, 0.1, -0.5}), kinematicsCovariance(0.05));
        filter.CorrectKinematics(one);
        kin.push_back(one.front());
        vectorLandmarks landmark;
        landmark.emplace_back(id + 10, Eigen::Vector3d(id, 1, 2), 0.01 * Eigen::Matrix3d::Identity());
        filter.CorrectLandmarks(landmark);
    }
    const RobotState prior = filter.getState();
    const auto positions = filter.getEstimatedContactPositions();
    std::vector<int> retained;
    for (int i = 0; i < prior.dimP(); ++i) {
        bool drop = false;
        for (int id : {1, 3, 4}) {
            const int first = 3 * positions.at(id) - 6;
            drop = drop || (i >= first && i < first + 3);
        }
        if (!drop) retained.push_back(i);
    }
    filter.setContacts({{1, false}, {3, false}, {4, false}});
    vectorKinematics dropped{kin[3], kin[0], kin[2]};
    filter.CorrectKinematics(dropped);
    const Eigen::MatrixXd actual = filter.getState().getP();
    const Eigen::MatrixXd P = prior.getP();
    REQUIRE(actual.rows() == static_cast<int>(retained.size()));
    for (int i = 0; i < actual.rows(); ++i)
        for (int j = 0; j < actual.cols(); ++j)
            REQUIRE(actual(i, j) == P(retained[i], retained[j]));
    REQUIRE(filter.getEstimatedLandmarks().size() == 4);
    REQUIRE(filter.getEstimatedContactPositions().size() == 1);
}
