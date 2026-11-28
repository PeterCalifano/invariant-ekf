#pragma once
#include <unsupported/Eigen/MatrixFunctions>
#include "InEKF.h"

namespace pose_reference {
using namespace inekf;

inline Eigen::Matrix4d hat(const Vector6d& xi) {
    Eigen::Matrix4d result=Eigen::Matrix4d::Zero();
    result.topLeftCorner<3,3>()=skew(xi.tail<3>());
    result.topRightCorner<3,1>()=xi.head<3>();
    return result;
}
inline Eigen::Matrix4d exp(const Vector6d& xi) { return hat(xi).exp(); }
inline Eigen::Matrix4d base(const PoseRobotState& state) {
    Eigen::Matrix4d T=Eigen::Matrix4d::Identity();
    T.topLeftCorner<3,3>()=state.getRotation();
    T.topRightCorner<3,1>()=state.getPosition();
    return T;
}

// Matrix exponentials of the full group algebra form an independent retraction
// reference, rather than calling the shipped exp/retract/adjoint implementation.
inline PoseRobotState retract(PoseRobotState state, const Eigen::VectorXd& dx, bool right=true) {
    const Eigen::MatrixXd X=state.getX();
    Eigen::MatrixXd algebra=Eigen::MatrixXd::Zero(X.rows(),X.cols());
    algebra.topLeftCorner<3,3>()=skew(dx.head<3>());
    algebra.block<3,1>(0,3)=dx.segment<3>(3);
    algebra.block<3,1>(0,4)=dx.segment<3>(6);
    for (int c=5; c<state.dimX(); ++c)
        algebra.block<3,1>(0,c)=dx.segment<3>(state.covarianceIndex(c));
    const Eigen::MatrixXd increment=algebra.exp();
    state.setX(right ? Eigen::MatrixXd(increment*X) : Eigen::MatrixXd(X*increment));
    for (const auto& [id,c] : state.contactIds()) {
        const Eigen::Matrix3d Q=state.getFeatureRotation(c);
        const Eigen::Matrix3d rotation=skew(dx.segment<3>(state.covarianceIndex(c)+3)).exp();
        state.setFeatureRotation(c,right ? Eigen::Matrix3d(rotation*Q) : Eigen::Matrix3d(Q*rotation));
    }
    state.setTheta(state.getTheta()+dx.tail(6));
    return state;
}

inline Vector6d error(const PoseRobotState& state, int id, const Eigen::Matrix4d& measured) {
    return Log_SE3(state.getContactPose(id).inverse()*base(state)*measured);
}

template<class Function>
inline Eigen::MatrixXd derivative(int columns, Function f) {
    constexpr double h=1e-4;
    const Eigen::VectorXd zero=Eigen::VectorXd::Zero(columns);
    Eigen::MatrixXd J(f(zero).rows(),columns);
    for (int c=0; c<columns; ++c) {
        Eigen::VectorXd step=zero;
        step[c]=h;
        J.col(c)=(f(-2*step)-8*f(-step)+8*f(step)-f(2*step))/(12*h);
    }
    return J;
}

inline Eigen::MatrixXd covariance(int n, double scale=0.02) {
    Eigen::MatrixXd A(n,n);
    for (int i=0; i<n; ++i)
        for (int j=0; j<n; ++j) A(i,j)=scale*std::sin(0.7+i*1.3+j*0.9);
    return A*A.transpose()+scale*Eigen::MatrixXd::Identity(n,n);
}
inline PoseRobotState initial() {
    PoseRobotState state;
    Vector6d x;
    x << 0.8,-0.5,0.6, 0.3,-0.2,0.5;
    const Eigen::Matrix4d T=exp(x);
    state.setRotation(T.topLeftCorner<3,3>());
    state.setPosition(T.topRightCorner<3,1>());
    state.setVelocity({0.1,-0.2,0.3});
    state.setP(covariance(15));
    return state;
}
inline vectorPoseKinematics measurements() {
    Vector6d x,y;
    x << 0.1,0.12,-0.6, 0.1,-0.2,0.05;
    y << -0.1,-0.15,-0.5, -0.2,0.1,0.15;
    const Eigen::MatrixXd C=covariance(12,0.003);
    return {{2,exp(x),C.topLeftCorner<6,6>()},{7,exp(y),C.bottomRightCorner<6,6>()}};
}
inline PoseInEKF initialized(ErrorType type=RightInvariant) {
    PoseRobotState s=initial();
    if (type==LeftInvariant) {
        const Eigen::MatrixXd inverse=s.groupAdjoint(true);
        s.setP(inverse*s.getP()*inverse.transpose());
    }
    PoseInEKF filter(s,PoseNoiseParams(),type);
    filter.setContacts({{2,true},{7,true}});
    const Eigen::MatrixXd C=covariance(12,0.003);
    filter.CorrectKinematics(measurements(),{{{2,7},C.topRightCorner<6,6>()}});
    return filter;
}
inline double meanDifference(const PoseRobotState& a, const PoseRobotState& b) {
    double norm=(a.getX()-b.getX()).norm()+(a.getTheta()-b.getTheta()).norm();
    for (const auto& [id,c] : a.contactIds()) norm+=(a.getContactPose(id)-b.getContactPose(id)).norm();
    return norm;
}
inline Eigen::MatrixXd rightCovariance(const PoseRobotState& s, ErrorType type) {
    if (type==RightInvariant) return s.getP();
    const Eigen::MatrixXd A=s.groupAdjoint();
    return A*s.getP()*A.transpose();
}
}
