/* ----------------------------------------------------------------------------
 * Baseline characterization: InEKF::CorrectKinematics (single-argument path)
 * and the contact lifecycle (augment / correct / marginalize).
 *
 * Also covers the correlated two-argument overload.
 * -------------------------------------------------------------------------- */
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "InEKF.h"
#include "test_helpers.hpp"

// Reference values from the unmodified library.
#define GOLDEN_CLX 0.105
#define GOLDEN_CLY 0.0475
#define GOLDEN_CLZ -0.5
#define GOLDEN_CRX 0.095
#define GOLDEN_CRY -0.0525
#define GOLDEN_CRZ -0.5

using namespace inekf;
using inekf_test::isSymmetric;
using inekf_test::isPSD;
using inekf_test::kinematicsCovariance;
using inekf_test::poseFromTranslation;

namespace {

// Augment the filter with a single contact id at relative translation d0.
void augmentContact(InEKF& filter, int id, const Eigen::Vector3d& d0, double position_std) {
    filter.setContacts({{id, true}});
    vectorKinematics kin;
    kin.emplace_back(id, poseFromTranslation(d0), kinematicsCovariance(position_std));
    filter.CorrectKinematics(kin);
}

// A filter with contacts 0 and 1 augmented at dl, dr (ready to be corrected).
InEKF makeTwoContactFilter(const Eigen::Vector3d& dl, const Eigen::Vector3d& dr, double std) {
    InEKF f = inekf_test::makeCanonicalFilter();
    f.setContacts({{0, true}, {1, true}});
    vectorKinematics kin;
    kin.emplace_back(0, poseFromTranslation(dl), kinematicsCovariance(std));
    kin.emplace_back(1, poseFromTranslation(dr), kinematicsCovariance(std));
    f.CorrectKinematics(kin);
    return f;
}

// The second-step (conflicting) measurements for the two-contact scenario.
vectorKinematics twoContactMeasurement(double std) {
    vectorKinematics kin;
    kin.emplace_back(0, poseFromTranslation(Eigen::Vector3d(0.11, 0.045, -0.5)),
                     kinematicsCovariance(std));
    kin.emplace_back(1, poseFromTranslation(Eigen::Vector3d(0.09, -0.055, -0.5)),
                     kinematicsCovariance(std));
    return kin;
}

}  // namespace

// ===========================================================================
// Correlated (two-argument) CorrectKinematics overload
// ===========================================================================

using CrossCovMap = std::map<std::pair<int, int>, Eigen::Matrix3d>;

TEST_CASE("Correlated CorrectKinematics with an empty map equals the single-arg path",
          "[kinematics][correlated]") {
    const Eigen::Vector3d dl(0.1, 0.05, -0.5), dr(0.1, -0.05, -0.5);
    const double std = 0.05;

    InEKF f_single = makeTwoContactFilter(dl, dr, std);
    f_single.setContacts({{0, true}, {1, true}});
    f_single.CorrectKinematics(twoContactMeasurement(std));

    InEKF f_two = makeTwoContactFilter(dl, dr, std);
    f_two.setContacts({{0, true}, {1, true}});
    f_two.CorrectKinematics(twoContactMeasurement(std), CrossCovMap{});

    REQUIRE((f_single.getState().getX() - f_two.getState().getX()).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(1e-12));
    REQUIRE((f_single.getState().getP() - f_two.getState().getP()).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(1e-12));
}

TEST_CASE("Correlated CorrectKinematics changes the posterior, scales with the cross block, "
          "and stays PSD", "[kinematics][correlated]") {
    const Eigen::Vector3d dl(0.1, 0.05, -0.5), dr(0.1, -0.05, -0.5);
    const double std = 0.05;

    auto runWithCross = [&](double scale) {
        InEKF f = makeTwoContactFilter(dl, dr, std);
        f.setContacts({{0, true}, {1, true}});
        CrossCovMap cross;
        if (scale != 0.0) {
            cross[{0, 1}] = scale * (std * std) * Eigen::Matrix3d::Identity();
        }
        f.CorrectKinematics(twoContactMeasurement(std), cross);
        return f.getState().getP();
    };

    Eigen::MatrixXd P_indep = runWithCross(0.0);
    Eigen::MatrixXd P_half = runWithCross(0.5);
    Eigen::MatrixXd P_full = runWithCross(0.9);

    // Every posterior remains a valid covariance.
    REQUIRE(isSymmetric(P_half));
    REQUIRE(isPSD(P_half));
    REQUIRE(isSymmetric(P_full));
    REQUIRE(isPSD(P_full));

    // The cross block has a measurable effect on the posterior.
    REQUIRE((P_half - P_indep).cwiseAbs().maxCoeff() > 1e-6);

    // Dose-response: a larger cross-correlation moves the posterior strictly
    // further from the independent solution (the cross term is a real knob).
    REQUIRE((P_full - P_indep).norm() > (P_half - P_indep).norm());
}

TEST_CASE("Correlated CorrectKinematics is symmetric in the contact-pair key ordering",
          "[kinematics][correlated]") {
    const Eigen::Vector3d dl(0.1, 0.05, -0.5), dr(0.1, -0.05, -0.5);
    const double std = 0.05;
    Eigen::Matrix3d block = 0.3 * (std * std) * Eigen::Matrix3d::Identity();

    InEKF f_ij = makeTwoContactFilter(dl, dr, std);
    f_ij.setContacts({{0, true}, {1, true}});
    CrossCovMap cross_ij;
    cross_ij[{0, 1}] = block;
    f_ij.CorrectKinematics(twoContactMeasurement(std), cross_ij);

    InEKF f_ji = makeTwoContactFilter(dl, dr, std);
    f_ji.setContacts({{0, true}, {1, true}});
    CrossCovMap cross_ji;
    cross_ji[{1, 0}] = block;
    f_ji.CorrectKinematics(twoContactMeasurement(std), cross_ji);

    REQUIRE((f_ij.getState().getX() - f_ji.getState().getX()).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(1e-12));
    REQUIRE((f_ij.getState().getP() - f_ji.getState().getP()).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(1e-12));
    REQUIRE(isSymmetric(f_ij.getState().getP()));
}

TEST_CASE("Correlated CorrectKinematics ignores cross entries for uncorrected contacts",
          "[kinematics][correlated]") {
    const Eigen::Vector3d dl(0.1, 0.05, -0.5), dr(0.1, -0.05, -0.5);
    const double std = 0.05;

    InEKF f_indep = makeTwoContactFilter(dl, dr, std);
    f_indep.setContacts({{0, true}, {1, true}});
    f_indep.CorrectKinematics(twoContactMeasurement(std));

    InEKF f_bogus = makeTwoContactFilter(dl, dr, std);
    f_bogus.setContacts({{0, true}, {1, true}});
    CrossCovMap cross;
    cross[{0, 99}] = (std * std) * Eigen::Matrix3d::Identity();  // 99 is not a contact
    f_bogus.CorrectKinematics(twoContactMeasurement(std), cross);

    // The bogus entry must be silently ignored => identical to independent case.
    REQUIRE((f_bogus.getState().getX() - f_indep.getState().getX()).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(1e-12));
    REQUIRE((f_bogus.getState().getP() - f_indep.getState().getP()).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(1e-12));
}

TEST_CASE("Correlated CorrectKinematics preserves the contact lifecycle", "[kinematics][correlated]") {
    const Eigen::Vector3d dl(0.1, 0.05, -0.5), dr(0.1, -0.05, -0.5);
    const double std = 0.05;

    // Augmentation through the two-argument path preserves the contact lifecycle.
    InEKF f = inekf_test::makeCanonicalFilter();
    f.setContacts({{0, true}, {1, true}});
    {
        vectorKinematics kin;
        kin.emplace_back(0, poseFromTranslation(dl), kinematicsCovariance(std));
        kin.emplace_back(1, poseFromTranslation(dr), kinematicsCovariance(std));
        CrossCovMap cross;
        cross[{0, 1}] = 0.3 * (std * std) * Eigen::Matrix3d::Identity();
        f.CorrectKinematics(kin, cross);
    }
    REQUIRE(f.getState().dimX() == 7);  // 5 + 2 contacts
    REQUIRE(f.getEstimatedContactPositions().count(0) == 1);
    REQUIRE(f.getEstimatedContactPositions().count(1) == 1);

    // Drop contact 1; correlated path must still marginalize it.
    f.setContacts({{0, true}, {1, false}});
    {
        vectorKinematics kin;
        kin.emplace_back(0, poseFromTranslation(dl), kinematicsCovariance(std));
        kin.emplace_back(1, poseFromTranslation(dr), kinematicsCovariance(std));
        f.CorrectKinematics(kin, CrossCovMap{});
    }
    REQUIRE(f.getState().dimX() == 6);
    REQUIRE(f.getEstimatedContactPositions().count(1) == 0);
    REQUIRE(isSymmetric(f.getState().getP()));
    REQUIRE(isPSD(f.getState().getP()));
}

TEST_CASE("CorrectKinematics augments state with a newly indicated contact", "[kinematics]") {
    InEKF filter = inekf_test::makeCanonicalFilter();
    const int dimX0 = filter.getState().dimX();
    const int dimP0 = filter.getState().dimP();

    Eigen::Vector3d d0(0.1, 0.05, -0.5);
    augmentContact(filter, 0, d0, 0.05);

    // State grew by one column / 3 covariance rows.
    REQUIRE(filter.getState().dimX() == dimX0 + 1);
    REQUIRE(filter.getState().dimP() == dimP0 + 3);
    // Contact registered at column index 5.
    auto positions = filter.getEstimatedContactPositions();
    REQUIRE(positions.count(0) == 1);
    REQUIRE(positions.at(0) == 5);
    // With identity base pose, the world contact position equals the measurement.
    REQUIRE((filter.getState().getVector(5) - d0).cwiseAbs().maxCoeff()
            == Catch::Approx(0.0).margin(1e-12));
    REQUIRE(isSymmetric(filter.getState().getP()));
    REQUIRE(isPSD(filter.getState().getP()));
}

TEST_CASE("CorrectKinematics innovation matches the closed-form residual", "[kinematics]") {
    InEKF filter = inekf_test::makeCanonicalFilter();
    Eigen::Vector3d d0(0.1, 0.05, -0.5);
    augmentContact(filter, 0, d0, 0.05);

    // Second, conflicting measurement on the already-estimated contact.
    Eigen::Vector3d d1(0.12, 0.04, -0.49);
    filter.setContacts({{0, true}});
    vectorKinematics kin;
    kin.emplace_back(0, poseFromTranslation(d1), kinematicsCovariance(0.05));
    filter.CorrectKinematics(kin);

    // WorldCentric innovation: Z = R*pose_t - (d - p) = d1 - d0 (R=I, p=0, d=d0).
    Eigen::VectorXd Z = filter.getInnovation();
    REQUIRE(Z.rows() == 3);
    REQUIRE((Z - (d1 - d0)).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(1e-12));
    const RobotState posterior = filter.getState();
    const Eigen::Vector3d residual = posterior.getRotation() * d1
                                     - (posterior.getVector(5) - posterior.getPosition());
    REQUIRE((filter.getResidual() - residual).norm() < 1e-12);
}

TEST_CASE("CorrectKinematics moves the relative contact estimate toward the measurement",
          "[kinematics]") {
    InEKF filter = inekf_test::makeCanonicalFilter();
    Eigen::Vector3d d0(0.1, 0.05, -0.5);
    augmentContact(filter, 0, d0, 0.05);

    Eigen::Vector3d d1(0.12, 0.04, -0.49);
    filter.setContacts({{0, true}});
    vectorKinematics kin;
    kin.emplace_back(0, poseFromTranslation(d1), kinematicsCovariance(0.05));
    filter.CorrectKinematics(kin);

    RobotState s = filter.getState();
    Eigen::Vector3d rel = s.getVector(5) - s.getPosition();  // contact relative to base
    // The corrected relative position is strictly closer to the new measurement.
    REQUIRE((rel - d1).norm() < (d0 - d1).norm());
    REQUIRE(isSymmetric(s.getP()));
    REQUIRE(isPSD(s.getP()));
}

TEST_CASE("CorrectKinematics marginalizes a dropped contact", "[kinematics]") {
    InEKF filter = inekf_test::makeCanonicalFilter();
    Eigen::Vector3d d0(0.1, 0.05, -0.5);
    augmentContact(filter, 0, d0, 0.05);
    const int dimX_with_contact = filter.getState().dimX();

    // Drop the contact.
    filter.setContacts({{0, false}});
    vectorKinematics kin;
    kin.emplace_back(0, poseFromTranslation(d0), kinematicsCovariance(0.05));
    filter.CorrectKinematics(kin);

    REQUIRE(filter.getState().dimX() == dimX_with_contact - 1);
    REQUIRE(filter.getEstimatedContactPositions().count(0) == 0);
    REQUIRE(isSymmetric(filter.getState().getP()));
    REQUIRE(isPSD(filter.getState().getP()));
}

TEST_CASE("CorrectKinematics golden pin: two-contact correction", "[kinematics][golden]") {
    // Deterministic scenario pinning the exact post-correction state so that any
    // unintended numerical change to the shared correction path is caught.
    InEKF filter = inekf_test::makeCanonicalFilter();
    Eigen::Vector3d dl(0.1, 0.05, -0.5);
    Eigen::Vector3d dr(0.1, -0.05, -0.5);
    // Augment both contacts.
    filter.setContacts({{0, true}, {1, true}});
    {
        vectorKinematics kin;
        kin.emplace_back(0, poseFromTranslation(dl), kinematicsCovariance(0.05));
        kin.emplace_back(1, poseFromTranslation(dr), kinematicsCovariance(0.05));
        filter.CorrectKinematics(kin);
    }
    // Correct with shifted measurements.
    Eigen::Vector3d dl1(0.11, 0.045, -0.5);
    Eigen::Vector3d dr1(0.09, -0.055, -0.5);
    filter.setContacts({{0, true}, {1, true}});
    {
        vectorKinematics kin;
        kin.emplace_back(0, poseFromTranslation(dl1), kinematicsCovariance(0.05));
        kin.emplace_back(1, poseFromTranslation(dr1), kinematicsCovariance(0.05));
        filter.CorrectKinematics(kin);
    }

    RobotState s = filter.getState();
    REQUIRE(isSymmetric(s.getP()));
    REQUIRE(isPSD(s.getP()));

    // GOLDEN values (captured from the unmodified library; see Stage 1).
    Eigen::Vector3d cl = s.getVector(5);  // left contact world position
    Eigen::Vector3d cr = s.getVector(6);  // right contact world position
    INFO("base position   = " << s.getPosition().transpose());
    INFO("left contact    = " << cl.transpose());
    INFO("right contact   = " << cr.transpose());
    INFO("P trace         = " << s.getP().trace());

    // Base stays anchored at the origin; each contact moves exactly halfway to
    // its new measurement (equal base/contact covariance, 50/50 innovation split).
    REQUIRE((s.getPosition()).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(1e-9));
    Eigen::Vector3d cl_golden(GOLDEN_CLX, GOLDEN_CLY, GOLDEN_CLZ);
    Eigen::Vector3d cr_golden(GOLDEN_CRX, GOLDEN_CRY, GOLDEN_CRZ);
    REQUIRE((cl - cl_golden).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(1e-9));
    REQUIRE((cr - cr_golden).cwiseAbs().maxCoeff() == Catch::Approx(0.0).margin(1e-9));
}
