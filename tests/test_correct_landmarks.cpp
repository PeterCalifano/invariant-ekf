/* ----------------------------------------------------------------------------
 * Baseline characterization: InEKF::CorrectLandmarks smoke test.
 *
 * Exercises the shared CorrectRightInvariant(Z, H, N) path from a second caller
 * so the Joseph-form update is covered independently of the kinematics path.
 * -------------------------------------------------------------------------- */
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "InEKF.h"
#include "test_helpers.hpp"

using namespace inekf;
using inekf_test::isSymmetric;
using inekf_test::isPSD;

TEST_CASE("Known prior landmarks correct pose without augmenting state", "[landmarks][numerics]") {
    RobotState initial;
    initial.setRotation(Exp_SO3({0.2, -0.1, 0.3}));
    initial.setPosition({1.0, -2.0, 0.4});
    InEKF filter(initial, NoiseParams(), ErrorType::RightInvariant);
    const Eigen::Vector3d landmark(2.0, 0.5, 1.0);
    filter.setPriorLandmarks({{42, landmark}});
    const Eigen::Matrix3d noise = 0.0025 * Eigen::Matrix3d::Identity();
    const Eigen::Vector3d shift(0.02, -0.01, 0.03);
    const Eigen::Vector3d measured = initial.getRotation().transpose() * (landmark - initial.getPosition()) + shift;
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, 15);
    H.block<3, 3>(0, 0) = skew(landmark);
    H.block<3, 3>(0, 6) = -Eigen::Matrix3d::Identity();
    const Eigen::MatrixXd K = H.transpose() * (H * H.transpose() + noise).inverse();
    filter.CorrectLandmarks({Landmark(42, measured, noise)});
    REQUIRE(filter.getState().dimP() == 15);
    REQUIRE(filter.getEstimatedLandmarks().empty());
    REQUIRE((filter.getKalmanGain() - K).norm() < 1e-12);
    const Eigen::VectorXd delta = K * initial.getRotation() * shift;
    REQUIRE((filter.getState().getX() - Exp_SEK3(delta.head(9)) * initial.getX()).norm() < 1e-12);
    REQUIRE(isPSD(filter.getState().getP()));
}

TEST_CASE("CorrectLandmarks augments a new landmark then corrects on re-observation",
          "[landmarks]") {
    InEKF filter = inekf_test::makeCanonicalFilter();

    const int id = 7;
    // Relative position of the landmark, expressed in the IMU frame.
    Eigen::Vector3d rel_pos(1.0, 0.5, 0.2);
    Eigen::Matrix3d cov = (0.05 * 0.05) * Eigen::Matrix3d::Identity();

    const int dimX0 = filter.getState().dimX();
    const int dimP0 = filter.getState().dimP();

    // First observation of a previously-unseen landmark augments the state.
    {
        vectorLandmarks measured;
        measured.emplace_back(id, rel_pos, cov);
        filter.CorrectLandmarks(measured);
    }
    REQUIRE(filter.getState().dimX() == dimX0 + 1);
    REQUIRE(filter.getState().dimP() == dimP0 + 3);
    REQUIRE(filter.getEstimatedLandmarks().count(id) == 1);
    REQUIRE(isSymmetric(filter.getState().getP()));
    REQUIRE(isPSD(filter.getState().getP()));

    // Second, slightly conflicting observation triggers the estimated-landmark
    // correction through the shared CorrectRightInvariant(Z, H, N) path.
    {
        vectorLandmarks measured;
        measured.emplace_back(id, rel_pos + Eigen::Vector3d(0.02, -0.01, 0.0), cov);
        filter.CorrectLandmarks(measured);
    }
    // No new augmentation on re-observation.
    REQUIRE(filter.getState().dimX() == dimX0 + 1);
    REQUIRE(isSymmetric(filter.getState().getP()));
    REQUIRE(isPSD(filter.getState().getP()));
}

TEST_CASE("RemoveLandmarks and KeepLandmarks marginalize estimated landmarks", "[landmarks]") {
    InEKF filter = inekf_test::makeCanonicalFilter();
    Eigen::Matrix3d cov = (0.05 * 0.05) * Eigen::Matrix3d::Identity();
    const int dimX0 = filter.getState().dimX();

    // Augment three landmarks.
    {
        vectorLandmarks measured;
        measured.emplace_back(1, Eigen::Vector3d(1.0, 0.0, 0.0), cov);
        measured.emplace_back(2, Eigen::Vector3d(0.0, 1.0, 0.0), cov);
        measured.emplace_back(3, Eigen::Vector3d(0.0, 0.0, 1.0), cov);
        filter.CorrectLandmarks(measured);
    }
    REQUIRE(filter.getState().dimX() == dimX0 + 3);

    // Remove one landmark: state shrinks by one column, P stays symmetric PSD.
    filter.RemoveLandmarks(2);
    REQUIRE(filter.getState().dimX() == dimX0 + 2);
    REQUIRE(filter.getEstimatedLandmarks().count(2) == 0);
    REQUIRE(isSymmetric(filter.getState().getP()));
    REQUIRE(isPSD(filter.getState().getP()));

    // Keep only landmark 1: landmark 3 is marginalized out.
    filter.KeepLandmarks(std::vector<int>{1});
    REQUIRE(filter.getState().dimX() == dimX0 + 1);
    REQUIRE(filter.getEstimatedLandmarks().count(1) == 1);
    REQUIRE(filter.getEstimatedLandmarks().count(3) == 0);
    REQUIRE(isSymmetric(filter.getState().getP()));
    REQUIRE(isPSD(filter.getState().getP()));
}
