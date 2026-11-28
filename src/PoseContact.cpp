#include "PoseContact.h"
#include <stdexcept>

namespace inekf {

PoseContactLinearization LinearizePoseContact(const PoseRobotState& state, int column,
                                            const Eigen::Matrix4d& measured_pose) {
    Eigen::Matrix4d base = Eigen::Matrix4d::Identity(), foot = base;
    base.topLeftCorner<3,3>() = state.getRotation();
    base.topRightCorner<3,1>() = state.getPosition();
    foot.topLeftCorner<3,3>() = state.getFeatureRotation(column);
    foot.topRightCorner<3,1>() = state.getVector(column);
    if (!IsSE3(measured_pose)) throw std::invalid_argument("invalid FK pose");
    const Eigen::Matrix4d prediction = base*measured_pose;
    Eigen::Matrix4d relative = Eigen::Matrix4d::Identity();
    relative.topLeftCorner<3,3>() = foot.topLeftCorner<3,3>().transpose()*prediction.topLeftCorner<3,3>();
    relative.topRightCorner<3,1>() = foot.topLeftCorner<3,3>().transpose()
        *(prediction.topRightCorner<3,1>()-foot.topRightCorner<3,1>());
    const Vector6d e = Log_SE3(relative);
    const Matrix6d J = RightJacobianInverse_SE3(e);
    Eigen::MatrixXd D = Eigen::MatrixXd::Zero(6,state.dimP());
    const Eigen::Vector3d d = state.getVector(column);
    const int first = state.covarianceIndex(column);
    // This is Ad(prediction^-1)*D_world, evaluated using relative positions
    // before multiplication to avoid subtracting large world-origin products.
    const Eigen::Matrix3d Rt = prediction.topLeftCorner<3,3>().transpose();
    D.topLeftCorner<3,3>() = Rt*skew(d-prediction.topRightCorner<3,1>());
    D.block<3,3>(0,6) = Rt;
    D.block<3,3>(0,first) = -Rt;
    D.block<3,3>(0,first+3) = -D.topLeftCorner<3,3>();
    D.block<3,3>(3,0) = Rt;
    D.block<3,3>(3,first+3) = -Rt;
    return {-e, J*D, -J};
}

}
