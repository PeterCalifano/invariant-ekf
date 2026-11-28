#ifndef INEKF_POSE_CONTACT_H
#define INEKF_POSE_CONTACT_H

#include "RobotState.h"
#include "LieGroup.h"

namespace inekf {

struct PoseContactLinearization {
    Vector6d innovation;
    Eigen::MatrixXd state_jacobian; // derivative of e under right-invariant retraction
    Matrix6d noise_jacobian;       // derivative of innovation wrt right-local FK noise
};

// e = Log(T_WF^-1 T_WI Z_IF). Innovation = -e = H*dx + noise_jacobian*n.
PoseContactLinearization LinearizePoseContact(const PoseRobotState& state, int column,
                                            const Eigen::Matrix4d& measured_pose);

}
#endif
