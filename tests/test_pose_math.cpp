#include <catch2/catch_test_macros.hpp>
#include "PoseContact.h"
#include "pose_reference.hpp"
#include "test_helpers.hpp"
#include "contact_comparison.hpp"

using namespace inekf;
namespace ref=pose_reference;

template<class F,class V>
concept AcceptsMeasurements=requires(F& filter,const V& observations) { filter.CorrectKinematics(observations); };
static_assert(ContactModel<PointContactModel> && ContactModel<PoseContactModel> && !ContactModel<int>);
static_assert(AcceptsMeasurements<InEKF,vectorKinematics> && AcceptsMeasurements<PoseInEKF,vectorPoseKinematics>);
static_assert(!AcceptsMeasurements<InEKF,vectorPoseKinematics> && !AcceptsMeasurements<PoseInEKF,vectorKinematics>);
static_assert(!std::is_polymorphic_v<InEKF> && !std::is_polymorphic_v<PoseInEKF>);
struct LegacyStateStorage { StateType type; Eigen::MatrixXd X; Eigen::VectorXd theta; Eigen::MatrixXd P; };
static_assert(sizeof(RobotState)==sizeof(LegacyStateStorage));

TEST_CASE("Pose group retraction and adjoint agree with independent matrix exponentials", "[pose][math]") {
    const auto filter=ref::initialized();
    const PoseRobotState state=filter.getState();
    REQUIRE(state.dimP()==27);
    REQUIRE(state.covarianceIndex(5)==9);
    REQUIRE(state.covarianceIndex(6)==15);
    const Eigen::MatrixXd A=state.groupAdjoint();
    REQUIRE((A*state.groupAdjoint(true)-Eigen::MatrixXd::Identity(27,27)).norm()<1e-12);
    for (int c=0; c<27; ++c) {
        Eigen::VectorXd dx=Eigen::VectorXd::Zero(27);
        dx[c]=0.01;
        for (bool right : {false,true}) {
            PoseRobotState actual=state;
            actual.retract(dx,right);
            REQUIRE(ref::meanDifference(actual,ref::retract(state,dx,right))<1e-12);
        }
        REQUIRE(ref::meanDifference(ref::retract(state,A*dx),ref::retract(state,dx,false))<1e-12);
    }
}

TEST_CASE("Pose state and noise Jacobians match independent high-order finite differences", "[pose][math]") {
    const auto filter=ref::initialized();
    const PoseRobotState state=filter.getState();
    Vector6d shift;
    shift << 0.02,-0.03,0.01, 0.2,-0.15,0.1;
    auto measurement=ref::measurements().front();
    measurement.pose=measurement.pose*ref::exp(shift);
    const auto actual=LinearizePoseContact(state,5,measurement.pose);
    const Eigen::MatrixXd H=ref::derivative(27,[&](const Eigen::VectorXd& dx) -> Eigen::VectorXd {
        return ref::error(ref::retract(state,dx),2,measurement.pose);
    });
    const Eigen::MatrixXd J=ref::derivative(6,[&](const Eigen::VectorXd& noise) -> Eigen::VectorXd {
        return -ref::error(state,2,measurement.pose*ref::exp(noise));
    });
    REQUIRE((actual.state_jacobian-H).norm()<2e-10);
    REQUIRE((actual.noise_jacobian-J).norm()<2e-10);
}

TEST_CASE("Pose Jacobians retain the zero-residual structure at large world origins", "[pose][math]") {
    PoseRobotState initial=ref::initial();
    initial.setPosition({1e9,-2e9,3e9});
    PoseInEKF filter(initial,PoseNoiseParams(),RightInvariant);
    filter.setContacts({{2,true}});
    const auto measurement=ref::measurements().front();
    filter.CorrectKinematics({measurement});
    const auto state=filter.getState();
    const auto result=LinearizePoseContact(state,5,measurement.pose);
    REQUIRE(result.innovation.norm()<1e-12);
    REQUIRE(result.state_jacobian.topLeftCorner<3,3>().norm()<1e-12);
    REQUIRE(result.state_jacobian.block<3,3>(0,12).norm()<1e-12);
}

TEST_CASE("Joint pose initialization matches an independently constructed latent Gaussian", "[pose][math]") {
    const Eigen::MatrixXd raw=ref::covariance(12,0.003);
    for (ErrorType type : {RightInvariant,LeftInvariant}) {
        const auto filter=ref::initialized(type);
        const auto state=filter.getState();
        const PoseRobotState initial=ref::initial();
        Eigen::MatrixXd latent=Eigen::MatrixXd::Zero(27,27);
        latent.topLeftCorner(15,15)=initial.getP();
        latent.bottomRightCorner(12,12)=raw;
        Eigen::MatrixXd lift=Eigen::MatrixXd::Zero(27,27);
        lift.topLeftCorner(9,9).setIdentity();
        lift.block<6,6>(21,9).setIdentity();
        const auto kin=ref::measurements();
        for (int i=0; i<2; ++i) {
            const Eigen::Matrix4d foot=ref::base(initial)*kin[i].pose;
            const Eigen::Matrix3d Q=foot.topLeftCorner<3,3>();
            lift.block<3,3>(9+6*i,6).setIdentity();
            lift.block<3,3>(12+6*i,0).setIdentity();
            lift.block<3,3>(9+6*i,15+6*i)=-Q;
            lift.block<3,3>(12+6*i,18+6*i)=-Q;
            REQUIRE((state.getContactPose(kin[i].id)-foot).norm()<1e-12);
        }
        REQUIRE((ref::rightCovariance(state,type)-lift*latent*lift.transpose()).norm()<1e-11);
        REQUIRE(inekf_test::isPSD(state.getP()));
        REQUIRE(filter.getInnovation().rows()==0);
    }
}

TEST_CASE("Touchdown tangent Jacobians follow FK composition and measurement-noise sign", "[pose][math]") {
    const PoseRobotState initial=ref::initial();
    const auto measurement=ref::measurements().front();
    const Eigen::Matrix4d nominal=ref::base(initial)*measurement.pose;
    const Eigen::MatrixXd J=ref::derivative(21,[&](const Eigen::VectorXd& delta) -> Eigen::VectorXd {
        const PoseRobotState navigation=ref::retract(initial,delta.head(15));
        const Eigen::Matrix4d truth=ref::base(navigation)*measurement.pose*ref::exp(-delta.tail(6));
        Vector6d error;
        const Eigen::Matrix3d navigation_error=skew(delta.head<3>()).exp();
        error.head<3>()=truth.topRightCorner<3,1>()-navigation_error*nominal.topRightCorner<3,1>();
        Eigen::Matrix4d orientation_error=Eigen::Matrix4d::Identity();
        orientation_error.topLeftCorner<3,3>()=truth.topLeftCorner<3,3>()*nominal.topLeftCorner<3,3>().transpose();
        error.tail<3>()=Log_SE3(orientation_error).tail<3>();
        return error;
    });
    Eigen::MatrixXd expected=Eigen::MatrixXd::Zero(6,21);
    expected.block<3,3>(0,6).setIdentity();
    expected.block<3,3>(3,0).setIdentity();
    expected.block<3,3>(0,15)=-nominal.topLeftCorner<3,3>();
    expected.block<3,3>(3,18)=-nominal.topLeftCorner<3,3>();
    REQUIRE((J-expected).norm()<2e-10);
}

TEST_CASE("Pose correction matches dense latent-Gaussian conditioning", "[pose][math]") {
    for (ErrorType type : {RightInvariant,LeftInvariant}) {
        auto filter=ref::initialized(type);
        const PoseRobotState before=filter.getState();
        auto kin=ref::measurements();
        Vector6d shift;
        shift << 0.01,-0.02,0.005, 0.03,-0.04,0.02;
        kin[0].pose=kin[0].pose*ref::exp(shift);
        const Eigen::MatrixXd raw=ref::covariance(12,0.003);
        const Eigen::MatrixXd H=ref::derivative(27,[&](const Eigen::VectorXd& dx) -> Eigen::VectorXd {
            Eigen::VectorXd e(12);
            const auto perturbed=ref::retract(before,dx);
            for (int i=0; i<2; ++i) e.segment<6>(6*i)=ref::error(perturbed,kin[i].id,kin[i].pose);
            return e;
        });
        const Eigen::MatrixXd J=ref::derivative(12,[&](const Eigen::VectorXd& noise) -> Eigen::VectorXd {
            Eigen::VectorXd e(12);
            for (int i=0; i<2; ++i) e.segment<6>(6*i)=-ref::error(before,kin[i].id,kin[i].pose*ref::exp(noise.segment<6>(6*i)));
            return e;
        });
        Eigen::VectorXd innovation(12);
        for (int i=0; i<2; ++i) innovation.segment<6>(6*i)=-ref::error(before,kin[i].id,kin[i].pose);
        Eigen::MatrixXd latent=Eigen::MatrixXd::Zero(39,39);
        latent.topLeftCorner(27,27)=ref::rightCovariance(before,type);
        latent.bottomRightCorner(12,12)=raw;
        Eigen::MatrixXd observation(12,39);
        observation << H,J;
        const Eigen::MatrixXd cross=latent.topRows(27)*observation.transpose();
        const Eigen::MatrixXd K=cross*(observation*latent*observation.transpose()).inverse();
        Eigen::MatrixXd identity=Eigen::MatrixXd::Zero(27,39);
        identity.leftCols(27).setIdentity();
        const Eigen::MatrixXd projection=identity-K*observation;
        const Eigen::MatrixXd expected=projection*latent*projection.transpose();
        const PoseRobotState mean=ref::retract(before,K*innovation);
        filter.CorrectKinematics(kin,{{{2,7},raw.topRightCorner<6,6>()}});
        REQUIRE((filter.getKalmanGain()-K).norm()<2e-9);
        REQUIRE((ref::rightCovariance(filter.getState(),type)-expected).norm()<2e-10);
        REQUIRE(ref::meanDifference(filter.getState(),mean)<2e-10);
    }
}

TEST_CASE("Mixed pose correction and touchdown use the full correlated joint Gaussian", "[pose][math]") {
    for (ErrorType type : {RightInvariant,LeftInvariant}) {
        PoseRobotState initial=ref::initial();
        if (type==LeftInvariant) {
            const Eigen::MatrixXd A=initial.groupAdjoint(true);
            initial.setP(A*initial.getP()*A.transpose());
        }
        PoseInEKF filter(initial,PoseNoiseParams(),type);
        auto kin=ref::measurements();
        filter.setContacts({{2,true}});
        filter.CorrectKinematics({kin[0]});
        const PoseRobotState before=filter.getState();
        Vector6d shift;
        shift << 0.01,-0.02,0.005, 0.03,-0.04,0.02;
        kin[0].pose=kin[0].pose*ref::exp(shift);
        const Eigen::MatrixXd raw=ref::covariance(12,0.003);
        const Eigen::MatrixXd H=ref::derivative(21,[&](const Eigen::VectorXd& dx) -> Eigen::VectorXd {
            return ref::error(ref::retract(before,dx),2,kin[0].pose);
        });
        const Eigen::MatrixXd J=ref::derivative(6,[&](const Eigen::VectorXd& n) -> Eigen::VectorXd {
            return -ref::error(before,2,kin[0].pose*ref::exp(n));
        });
        const Eigen::Matrix4d new_foot=ref::base(before)*kin[1].pose;
        const Eigen::Matrix3d Q=new_foot.topLeftCorner<3,3>();
        Eigen::MatrixXd latent=Eigen::MatrixXd::Zero(33,33);
        latent.topLeftCorner(21,21)=ref::rightCovariance(before,type);
        latent.bottomRightCorner(12,12)=raw;
        Eigen::MatrixXd lift=Eigen::MatrixXd::Zero(27,33);
        lift.topLeftCorner(15,15).setIdentity();
        lift.block<6,6>(21,15).setIdentity();
        lift.block<3,3>(15,6).setIdentity();
        lift.block<3,3>(18,0).setIdentity();
        lift.block<3,3>(15,27)=-Q;
        lift.block<3,3>(18,30)=-Q;
        Eigen::MatrixXd observation=Eigen::MatrixXd::Zero(6,33);
        observation.leftCols(21)=H;
        observation.block<6,6>(0,21)=J;
        const Eigen::MatrixXd K=lift*latent*observation.transpose()*(observation*latent*observation.transpose()).inverse();
        const Eigen::MatrixXd projection=lift-K*observation;
        const Eigen::MatrixXd expected=projection*latent*projection.transpose();
        PoseRobotState joint=before;
        Eigen::MatrixXd X=Eigen::MatrixXd::Identity(7,7);
        X.topLeftCorner(6,6)=before.getX();
        X.block<3,1>(0,6)=new_foot.topRightCorner<3,1>();
        joint.setX(X);
        joint.setFeatureRotation(6,Q);
        joint.setFeatureIds({{2,5},{7,6}},{});
        joint.setP(lift*latent*lift.transpose());
        const PoseRobotState mean=ref::retract(joint,K*(-ref::error(before,2,kin[0].pose)));
        filter.setContacts({{7,true}});
        filter.CorrectKinematics(kin,{{{2,7},raw.topRightCorner<6,6>()}});
        REQUIRE((filter.getKalmanGain()-K).norm()<2e-9);
        REQUIRE((ref::rightCovariance(filter.getState(),type)-expected).norm()<2e-10);
        REQUIRE(ref::meanDifference(filter.getState(),mean)<2e-10);
        REQUIRE(inekf_test::isPSD(filter.getState().getP()));
    }
}

TEST_CASE("Pose and correlated-corner models retain identical first-order navigation information",
          "[pose][math][corners]") {
    const auto data=contact_comparison::inputs();
    NoiseParams point_noise;
    point_noise.setContactNoise(0.0);
    InEKF points(RobotState(),point_noise,RightInvariant);
    PoseInEKF poses(PoseRobotState(),PoseNoiseParams(),RightInvariant);
    for (int id=0; id<8; ++id) points.setContacts({{id,true}});
    poses.setContacts({{0,true},{1,true}});
    points.CorrectKinematics(data.points,data.point_cross);
    poses.CorrectKinematics(data.poses);
    const auto navigation=[](const Eigen::MatrixXd& full) {
        Eigen::Matrix<double,15,15> marginal;
        marginal.topLeftCorner<9,9>()=full.topLeftCorner<9,9>();
        marginal.topRightCorner<9,6>()=full.topRightCorner<9,6>();
        marginal.bottomLeftCorner<6,9>()=full.bottomLeftCorner<6,9>();
        marginal.bottomRightCorner<6,6>()=full.bottomRightCorner<6,6>();
        return marginal;
    };
    // Stationary nominal keeps the shared tangent fixed. IMU uncertainty and
    // biases still create relative information, avoiding a zero-gain comparison.
    Eigen::Matrix<double,6,1> imu;
    imu << 0,0,0,0,0,9.81;
    const double trace_before=navigation(poses.getState().getP()).trace();
    for (int i=0; i<10; ++i) {
        points.Propagate(imu,0.01);
        poses.Propagate(imu,0.01);
        points.CorrectKinematics(data.points,data.point_cross);
        poses.CorrectKinematics(data.poses);
        REQUIRE((navigation(points.getState().getP())-navigation(poses.getState().getP())).norm()<2e-10);
    }
    REQUIRE(poses.getKalmanGain().topRows(9).norm()>1e-4);
    REQUIRE(navigation(poses.getState().getP()).trace()!=trace_before);
}

TEST_CASE("Interleaved multiple old and new poses match a joint latent Gaussian", "[pose][math]") {
    for (ErrorType type : {RightInvariant,LeftInvariant}) {
        auto filter=ref::initialized(type);
        const auto before=filter.getState();
        const auto original=ref::measurements();
        Vector6d a,b,shift;
        a << 0.3,0.2,-0.6,0.1,0.2,-0.1;
        b << -0.2,-0.3,-0.4,-0.2,0.3,0.1;
        shift << 0.01,-0.02,0.005,0.03,-0.04,0.02;
        vectorPoseKinematics kin{
            original[0], {9,ref::exp(a),Matrix6d::Identity()},
            original[1], {12,ref::exp(b),Matrix6d::Identity()}};
        kin[0].pose=kin[0].pose*ref::exp(shift);
        kin[2].pose=kin[2].pose*ref::exp(-shift);
        const Eigen::MatrixXd raw=ref::covariance(24,0.003);
        std::map<std::pair<int,int>,Matrix6d> cross;
        for (int i=0; i<4; ++i) {
            kin[i].covariance=raw.block<6,6>(6*i,6*i);
            for (int j=0; j<i; ++j) {
                if ((i+j)%2) cross[{kin[i].id,kin[j].id}]=raw.block<6,6>(6*i,6*j);
                else cross[{kin[j].id,kin[i].id}]=raw.block<6,6>(6*j,6*i);
            }
        }
        const Eigen::MatrixXd H=ref::derivative(27,[&](const Eigen::VectorXd& dx) -> Eigen::VectorXd {
            const auto perturbed=ref::retract(before,dx);
            Eigen::VectorXd e(12);
            e << ref::error(perturbed,2,kin[0].pose),ref::error(perturbed,7,kin[2].pose);
            return e;
        });
        const Eigen::MatrixXd J=ref::derivative(12,[&](const Eigen::VectorXd& noise) -> Eigen::VectorXd {
            Eigen::VectorXd e(12);
            e << -ref::error(before,2,kin[0].pose*ref::exp(noise.head<6>())),
                 -ref::error(before,7,kin[2].pose*ref::exp(noise.tail<6>()));
            return e;
        });
        Eigen::MatrixXd latent=Eigen::MatrixXd::Zero(51,51);
        latent.topLeftCorner(27,27)=ref::rightCovariance(before,type);
        latent.bottomRightCorner(24,24)=raw;
        Eigen::MatrixXd lift=Eigen::MatrixXd::Zero(39,51);
        lift.topLeftCorner(21,21).setIdentity();
        lift.block<6,6>(33,21).setIdentity();
        PoseRobotState joint=before;
        Eigen::MatrixXd X=Eigen::MatrixXd::Identity(9,9);
        X.topLeftCorner(7,7)=before.getX();
        auto ids=before.contactIds();
        for (int i=0; i<2; ++i) {
            const int input=2*i+1, row=21+6*i;
            const Eigen::Matrix4d foot=ref::base(before)*kin[input].pose;
            lift.block<3,3>(row,6).setIdentity();
            lift.block<3,3>(row+3,0).setIdentity();
            lift.block<3,3>(row,27+6*input)=-foot.topLeftCorner<3,3>();
            lift.block<3,3>(row+3,30+6*input)=-foot.topLeftCorner<3,3>();
            X.block<3,1>(0,7+i)=foot.topRightCorner<3,1>();
            joint.setFeatureRotation(7+i,foot.topLeftCorner<3,3>());
            ids[kin[input].id]=7+i;
        }
        Eigen::MatrixXd observation=Eigen::MatrixXd::Zero(12,51);
        observation.leftCols(27)=H;
        observation.block(0,27,12,6)=J.leftCols(6);
        observation.block(0,39,12,6)=J.rightCols(6);
        const Eigen::MatrixXd K=lift*latent*observation.transpose()*(observation*latent*observation.transpose()).inverse();
        const Eigen::MatrixXd projection=lift-K*observation;
        const Eigen::MatrixXd expected=projection*latent*projection.transpose();
        joint.setX(X);
        joint.setFeatureIds(ids,{});
        joint.setP(lift*latent*lift.transpose());
        Eigen::VectorXd innovation(12);
        innovation << -ref::error(before,2,kin[0].pose),-ref::error(before,7,kin[2].pose);
        const auto mean=ref::retract(joint,K*innovation);
        filter.setContacts({{9,true},{12,true}});
        filter.CorrectKinematics(kin,cross);
        REQUIRE((filter.getKalmanGain()-K).norm()<2e-9);
        REQUIRE((ref::rightCovariance(filter.getState(),type)-expected).norm()<2e-10);
        REQUIRE(ref::meanDifference(filter.getState(),mean)<2e-10);
        filter.getState().validateLayout();
    }
}
