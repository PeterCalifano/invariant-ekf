#include <catch2/catch_test_macros.hpp>
#include <limits>
#include "pose_reference.hpp"
#include "PoseContact.h"
#include "test_helpers.hpp"

using namespace inekf;
namespace ref=pose_reference;

namespace {
PoseNoiseParams zeroNoise() {
    PoseNoiseParams noise;
    noise.setGyroscopeNoise(0.0);
    noise.setAccelerometerNoise(0.0);
    noise.setGyroscopeBiasNoise(0.0);
    noise.setAccelerometerBiasNoise(0.0);
    return noise;
}
Eigen::MatrixXd transition(const PoseRobotState& state, const Eigen::Vector3d& w,
                           const Eigen::Vector3d& a, double dt) {
    const int n=state.dimP();
    Eigen::MatrixXd A=Eigen::MatrixXd::Zero(n,n);
    A.block<3,3>(0,0)=-skew(w);
    A.block<3,3>(3,0)=-skew(a);
    A.block<3,3>(3,3)=-skew(w);
    A.block<3,3>(6,3).setIdentity();
    A.block<3,3>(6,6)=-skew(w);
    A.block<3,3>(0,n-6)=-Eigen::Matrix3d::Identity();
    A.block<3,3>(3,n-3)=-Eigen::Matrix3d::Identity();
    for (int c=5; c<state.dimX(); ++c) A.block<3,3>(state.covarianceIndex(c),state.covarianceIndex(c))=-skew(w);
    return (A*dt).exp();
}
Eigen::MatrixXd without(const Eigen::MatrixXd& P,int first,int count) {
    Eigen::MatrixXd result(P.rows()-count,P.cols()-count);
    for (int i=0; i<result.rows(); ++i)
        for (int j=0; j<result.cols(); ++j) result(i,j)=P(i+(i>=first)*count,j+(j>=first)*count);
    return result;
}
}

TEST_CASE("Pose propagation matches a continuous-system matrix exponential", "[pose][math][propagate]") {
    for (ErrorType type : {LeftInvariant,RightInvariant}) {
        auto filter=ref::initialized(type);
        filter.setNoiseParams(zeroNoise());
        const auto before=filter.getState();
        const Eigen::Vector3d a(0.5,-0.3,9.81);
        for (double angle : {0.0,1e-9,0.01,0.499999,0.500001}) {
            PoseInEKF run(before,zeroNoise(),type);
            const Eigen::Vector3d w=angle/0.01*Eigen::Vector3d(1,-2,3).normalized();
            const Eigen::MatrixXd Phi=transition(before,w,a,0.01);
            const Eigen::MatrixXd to_left=before.groupAdjoint(true);
            const Eigen::MatrixXd P_left=type==LeftInvariant ? before.getP()
                : Eigen::MatrixXd(to_left*before.getP()*to_left.transpose());
            Eigen::Matrix<double,6,1> imu;
            imu << w,a;
            run.Propagate(imu,0.01);
            Eigen::MatrixXd expected=Phi*P_left*Phi.transpose();
            if (type==RightInvariant) {
                const Eigen::MatrixXd A=run.getState().groupAdjoint();
                expected=(A*expected*A.transpose()).eval();
            }
            REQUIRE((run.getState().getP()-expected).norm()<2e-10);
            REQUIRE((run.getEstimatedContactPoses().at(2)-before.getContactPose(2)).norm()==0.0);
        }
    }
}

TEST_CASE("Interleaved pose and landmark blocks retain their group and propagation mathematics",
          "[pose][math][landmarks]") {
    const auto kin=ref::measurements();
    PoseInEKF filter(ref::initial(),zeroNoise(),RightInvariant);
    filter.setContacts({{2,true}});
    filter.CorrectKinematics({kin[0]});
    filter.CorrectLandmarks({Landmark(42,{1,0.2,-0.1},0.01*Eigen::Matrix3d::Identity())});
    filter.setContacts({{7,true}});
    filter.CorrectKinematics({kin[1]});
    const auto before=filter.getState();
    REQUIRE(before.dimP()==30);
    REQUIRE(before.covarianceIndex(7)==18);
    for (int i=0; i<30; ++i) {
        Eigen::VectorXd dx=Eigen::VectorXd::Zero(30);
        dx[i]=0.01;
        REQUIRE(ref::meanDifference(ref::retract(before,before.groupAdjoint()*dx),ref::retract(before,dx,false))<2e-12);
    }
    const Eigen::MatrixXd H=ref::derivative(30,[&](const Eigen::VectorXd& dx) -> Eigen::VectorXd {
        return ref::error(ref::retract(before,dx),7,kin[1].pose);
    });
    REQUIRE((H-LinearizePoseContact(before,7,kin[1].pose).state_jacobian).norm()<2e-10);
    Eigen::Matrix<double,6,1> imu;
    imu << 0.2,-0.1,0.3,0.5,-0.3,9.81;
    const Eigen::MatrixXd Phi=transition(before,imu.head<3>(),imu.tail<3>(),0.01);
    const Eigen::MatrixXd A=before.groupAdjoint(true);
    filter.Propagate(imu,0.01);
    const Eigen::MatrixXd B=filter.getState().groupAdjoint();
    REQUIRE((filter.getState().getP()-B*Phi*A*before.getP()*A.transpose()*Phi.transpose()*B.transpose()).norm()<2e-10);
}

TEST_CASE("Pose process noise transports full sole-frame covariance including cross terms", "[pose][math][propagate]") {
    const Matrix6d Q=ref::covariance(6,0.01);
    for (ErrorType type : {LeftInvariant,RightInvariant}) {
        auto with_noise=ref::initialized(type), without_noise=ref::initialized(type);
        PoseNoiseParams params=zeroNoise();
        without_noise.setNoiseParams(params);
        params.setContactNoise(Q);
        with_noise.setNoiseParams(params);
        const auto before=with_noise.getState();
        Eigen::MatrixXd Q_left=Eigen::MatrixXd::Zero(27,27);
        for (const auto& [id,column] : before.contactIds()) {
            Matrix6d B=Matrix6d::Identity();
            B.topLeftCorner<3,3>()=before.getRotation().transpose()*before.getFeatureRotation(column);
            const int first=before.covarianceIndex(column);
            Q_left.block<6,6>(first,first)=B*Q*B.transpose();
        }
        Eigen::Matrix<double,6,1> imu;
        imu << 0.2,-0.1,0.3, 0.5,-0.3,9.81;
        const Eigen::MatrixXd Phi=transition(before,imu.head<3>(),imu.tail<3>(),0.01);
        with_noise.Propagate(imu,0.01);
        without_noise.Propagate(imu,0.01);
        Eigen::MatrixXd expected=Phi*Q_left*Phi.transpose()*0.01;
        if (type==RightInvariant) {
            const Eigen::MatrixXd A=with_noise.getState().groupAdjoint();
            expected=(A*expected*A.transpose()).eval();
        }
        REQUIRE((with_noise.getState().getP()-without_noise.getState().getP()-expected).norm()<2e-12);
        REQUIRE(PoseNoiseParams().getContactCov().isZero(0.0));
    }
    PoseNoiseParams invalid;
    REQUIRE_THROWS_AS(invalid.setContactNoise(-Matrix6d::Identity()),std::invalid_argument);
}

TEST_CASE("Pose contact updates preserve global translation and yaw uncertainty", "[pose][math][gauge]") {
    auto filter=ref::initialized(RightInvariant);
    auto state=filter.getState();
    Eigen::MatrixXd gauge=Eigen::MatrixXd::Zero(27,4);
    gauge.block<3,3>(6,0).setIdentity();
    gauge(2,3)=1.0;
    for (const auto& [id,c] : state.contactIds()) {
        const int first=state.covarianceIndex(c);
        gauge.block<3,3>(first,0).setIdentity();
        gauge(first+5,3)=1.0;
    }
    for (const auto& m : ref::measurements()) {
        const auto linearization=LinearizePoseContact(state,state.contactIds().at(m.id),m.pose);
        REQUIRE((linearization.state_jacobian*gauge).norm()<1e-12);
    }
    state.setP(0.3*gauge*gauge.transpose()+0.01*Eigen::MatrixXd::Identity(27,27));
    filter.setState(state);
    const Eigen::MatrixXd prior=gauge.transpose()*state.getP()*gauge;
    for (int i=0; i<10; ++i) filter.CorrectKinematics(ref::measurements());
    REQUIRE((gauge.transpose()*filter.getState().getP()*gauge-prior).norm()<1e-10);
}

TEST_CASE("Full pose prediction and correction are equivariant under a world gauge change", "[pose][math][gauge]") {
    for (ErrorType type : {LeftInvariant,RightInvariant}) {
        auto original=ref::initialized(type);
        auto state=original.getState();
        Vector6d gauge;
        gauge << 1.1,-0.7,0.3,0,0,0.6;
        const Eigen::Matrix4d G=ref::exp(gauge);
        const Eigen::Matrix3d R=G.topLeftCorner<3,3>();
        const Eigen::Vector3d t=G.topRightCorner<3,1>();
        Eigen::MatrixXd X=state.getX(), B=Eigen::MatrixXd::Identity(27,27);
        X.topLeftCorner<3,3>()=R*state.getRotation();
        X.block<3,1>(0,3)=R*state.getVelocity();
        X.block<3,1>(0,4)=R*state.getPosition()+t;
        for (int k=0; k<3; ++k) B.block<3,3>(3*k,3*k)=R;
        B.block<3,3>(6,0)=skew(t)*R;
        for (const auto& [id,c] : state.contactIds()) {
            X.block<3,1>(0,c)=R*state.getVector(c)+t;
            const int first=state.covarianceIndex(c);
            B.block<3,3>(first,first)=R;
            B.block<3,3>(first,0)=skew(t)*R;
            B.block<3,3>(first+3,first+3)=R;
            state.setFeatureRotation(c,R*state.getFeatureRotation(c));
        }
        state.setX(X);
        if (type==RightInvariant) state.setP(B*state.getP()*B.transpose());
        PoseInEKF transformed(state,PoseNoiseParams(),type);
        Eigen::Matrix<double,6,1> imu;
        imu << 0.2,-0.1,0.3,0.5,-0.3,9.81;
        auto kin=ref::measurements();
        Vector6d shift;
        shift << 0.01,-0.02,0.005,0.03,-0.04,0.02;
        kin[0].pose=kin[0].pose*ref::exp(shift);
        for (auto* filter : {&original,&transformed}) {
            filter->Propagate(imu,0.01);
            filter->CorrectKinematics(kin);
        }
        REQUIRE((ref::base(transformed.getState())-G*ref::base(original.getState())).norm()<2e-11);
        for (int id : {2,7})
            REQUIRE((transformed.getEstimatedContactPoses().at(id)-G*original.getEstimatedContactPoses().at(id)).norm()<2e-11);
        const Eigen::MatrixXd expected=type==LeftInvariant ? original.getState().getP()
            : Eigen::MatrixXd(B*original.getState().getP()*B.transpose());
        REQUIRE((transformed.getState().getP()-expected).norm()<2e-10);
    }
}

TEST_CASE("Interleaved landmarks, pose liftoff and reacquisition retain the correct marginal", "[pose][lifecycle]") {
    const auto kin=ref::measurements();
    PoseInEKF filter(ref::initial(),PoseNoiseParams(),RightInvariant);
    filter.setContacts({{2,true}});
    filter.CorrectKinematics({kin[0]});
    filter.CorrectLandmarks({Landmark(42,{1,0.2,-0.1},0.01*Eigen::Matrix3d::Identity())});
    filter.setContacts({{7,true}});
    filter.CorrectKinematics({kin[1]});
    const PoseRobotState before=filter.getState();
    REQUIRE(before.dimP()==30);
    REQUIRE(before.covarianceIndex(6)==15);
    REQUIRE(before.covarianceIndex(7)==18);
    const Eigen::Matrix4d kept=before.getContactPose(7);
    const Eigen::MatrixXd expected_landmark=without(before.getP(),15,3);
    filter.RemoveLandmarks(42);
    REQUIRE((filter.getState().getP()-expected_landmark).norm()==0.0);
    REQUIRE((filter.getState().getContactPose(7)-kept).norm()==0.0);
    filter.setContacts({{2,false}});
    filter.CorrectKinematics({});
    REQUIRE((filter.getState().getP()-without(expected_landmark,9,6)).norm()==0.0);
    REQUIRE(filter.getState().dimP()==21);
    REQUIRE((filter.getState().getContactPose(7)-kept).norm()==0.0);
    filter.setContacts({{2,true}});
    auto reacquired=kin[0];
    reacquired.pose(0,3)+=0.1;
    const Eigen::Matrix4d expected=ref::base(filter.getState())*reacquired.pose;
    filter.CorrectKinematics({reacquired});
    REQUIRE(filter.getState().dimP()==27);
    REQUIRE((filter.getState().getContactPose(2)-expected).norm()<1e-12);
    filter.getState().validateLayout();
    filter.clear();
    REQUIRE(filter.getState().dimP()==15);
    REQUIRE(filter.getEstimatedContactPoses().empty());
    filter.getState().validateLayout();
}

TEST_CASE("Pose snapshot restoration preserves complete joint state and future updates", "[pose][lifecycle]") {
    for (ErrorType type : {LeftInvariant,RightInvariant}) {
        auto filter=ref::initialized(type);
        filter.CorrectLandmarks({Landmark(42,{1,0.2,-0.1},0.01*Eigen::Matrix3d::Identity())});
        const auto snapshot=filter.getState();
        PoseInEKF restored(snapshot,filter.getNoiseParams(),type);
        PoseInEKF assigned(PoseRobotState(),PoseNoiseParams(),type);
        assigned.setState(snapshot);
        auto kin=ref::measurements();
        kin[0].pose(0,3)+=0.02;
        for (auto* f : {&filter,&restored,&assigned}) f->CorrectKinematics(kin);
        REQUIRE(ref::meanDifference(filter.getState(),restored.getState())<1e-12);
        REQUIRE((filter.getState().getP()-restored.getState().getP()).norm()<1e-12);
        REQUIRE((filter.getState().getP()-assigned.getState().getP()).norm()<1e-12);
        REQUIRE(restored.getEstimatedLandmarks()==filter.getEstimatedLandmarks());
    }
}

TEST_CASE("Landmark and absolute position updates retain pose-rotation cross covariance", "[pose][math]") {
    auto filter=ref::initialized(RightInvariant);
    auto before=filter.getState();
    const Eigen::Vector3d landmark(2,0.5,1);
    filter.setPriorLandmarks({{42,landmark}});
    const Eigen::Vector3d shift(0.02,-0.01,0.03);
    const Eigen::Vector3d measured=before.getRotation().transpose()*(landmark-before.getPosition())+shift;
    Eigen::MatrixXd H=Eigen::MatrixXd::Zero(3,27);
    H.topLeftCorner<3,3>()=skew(landmark);
    H.block<3,3>(0,6)=-Eigen::Matrix3d::Identity();
    const Eigen::MatrixXd P=before.getP();
    const Eigen::MatrixXd K=P*H.transpose()*(H*P*H.transpose()+0.01*Eigen::Matrix3d::Identity()).inverse();
    const auto expected=ref::retract(before,K*before.getRotation()*shift);
    filter.CorrectLandmarks({Landmark(42,measured,0.01*Eigen::Matrix3d::Identity())});
    REQUIRE(ref::meanDifference(filter.getState(),expected)<1e-11);
    REQUIRE((filter.getState().getFeatureRotation(5)-before.getFeatureRotation(5)).norm()>1e-7);
    before=filter.getState();
    filter.CorrectContactPositionBatched({2,7},{0,0,-0.5},0.01*Eigen::Matrix3d::Identity(),{0,0,1});
    REQUIRE((filter.getState().getFeatureRotation(5)-before.getFeatureRotation(5)).norm()>1e-7);
    REQUIRE(inekf_test::isPSD(filter.getState().getP()));
}

TEST_CASE("Invalid pose batches and singular mixed touchdown fail atomically", "[pose][failure]") {
    auto filter=ref::initialized();
    const PoseRobotState before=filter.getState();
    const auto check=[&] {
        REQUIRE(ref::meanDifference(before,filter.getState())==0.0);
        REQUIRE((before.getP()-filter.getState().getP()).norm()==0.0);
        REQUIRE(filter.getEstimatedContactPositions()==before.contactIds());
    };
    auto kin=ref::measurements();
    REQUIRE_THROWS_AS(filter.CorrectKinematics({kin[0],kin[0]}),std::invalid_argument);
    check();
    REQUIRE_THROWS_AS(filter.CorrectKinematics(kin,{{{2,7},Matrix6d::Identity()}}),std::invalid_argument);
    check();
    Matrix6d C=0.0001*Matrix6d::Identity();
    C(0,1)=0.00002;
    REQUIRE_THROWS_AS(filter.CorrectKinematics(kin,{{{2,7},C},{{7,2},C}}),std::invalid_argument);
    check();
    kin[0].pose(0,0)=2.0;
    REQUIRE_THROWS_AS(filter.CorrectKinematics(kin),std::invalid_argument);
    check();
    kin=ref::measurements();
    Vector6d branch=Vector6d::Zero();
    branch[4]=std::acos(-1.0)-1e-9;
    kin[0].pose=kin[0].pose*ref::exp(branch);
    REQUIRE_THROWS_AS(filter.CorrectKinematics(kin),std::invalid_argument);
    check();
    PoseRobotState exact;
    exact.setP(Eigen::MatrixXd::Zero(15,15));
    PoseInEKF singular(exact,zeroNoise(),RightInvariant);
    auto zero=ref::measurements();
    for (auto& m : zero) m.covariance.setZero();
    singular.setContacts({{2,true}});
    singular.CorrectKinematics({zero[0]});
    const auto prior=singular.getState();
    singular.setContacts({{7,true}});
    REQUIRE_THROWS_AS(singular.CorrectKinematics(zero),std::runtime_error);
    REQUIRE(ref::meanDifference(singular.getState(),prior)==0.0);
    REQUIRE((singular.getState().getP()-prior.getP()).norm()==0.0);
    REQUIRE(singular.getEstimatedContactPositions().count(7)==0);
}

TEST_CASE("Pose propagation rejects invalid time and IMU input before mutation", "[pose][failure]") {
    auto filter=ref::initialized();
    const PoseRobotState before=filter.getState();
    const Eigen::Matrix<double,6,1> imu=Eigen::Matrix<double,6,1>::Zero();
    for (double dt : {0.0,-0.001,std::numeric_limits<double>::quiet_NaN()}) {
        REQUIRE_THROWS_AS(filter.Propagate(imu,dt),std::invalid_argument);
        REQUIRE(ref::meanDifference(before,filter.getState())==0.0);
        REQUIRE((before.getP()-filter.getState().getP()).norm()==0.0);
    }
    Eigen::Matrix<double,6,1> invalid=imu;
    invalid[3]=std::numeric_limits<double>::infinity();
    REQUIRE_THROWS_AS(filter.Propagate(invalid,0.001),std::invalid_argument);
    REQUIRE((before.getP()-filter.getState().getP()).norm()==0.0);
}
