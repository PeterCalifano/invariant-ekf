#pragma once
#include "InEKF.h"

namespace contact_comparison {
using namespace inekf;
struct Inputs {
    vectorKinematics points;
    std::map<std::pair<int,int>,Eigen::Matrix3d> point_cross;
    vectorPoseKinematics poses;
};

// Four noncollinear corners share one six-axis FK perturbation. Independent
// 1 mm corner noise regularizes the physical deformation directions. The pose
// covariance is the information-equivalent six-axis covariance at this pose.
inline Inputs inputs() {
    Inputs result;
    Eigen::Matrix<double,12,6> J;
    std::vector<Eigen::Vector3d> corners;
    for (int i=0; i<4; ++i) {
        corners.emplace_back((i%2 ? 1 : -1)*0.1,(i/2 ? 1 : -1)*0.05,0.0);
        J.block<3,3>(3*i,0).setIdentity();
        J.block<3,3>(3*i,3)=-skew(corners.back());
    }
    const Matrix6d fk_cov=0.0025*Matrix6d::Identity();
    const Eigen::Matrix<double,12,12> C=J*fk_cov*J.transpose()
        +1e-6*Eigen::Matrix<double,12,12>::Identity();
    const Matrix6d information=J.transpose()*C.ldlt().solve(J);
    const Matrix6d pose_cov=information.ldlt().solve(Matrix6d::Identity());
    for (int foot=0; foot<2; ++foot) {
        Eigen::Matrix4d T=Eigen::Matrix4d::Identity();
        T.topRightCorner<3,1>()=Eigen::Vector3d(0.1,foot ? -0.12 : 0.12,-0.5);
        result.poses.emplace_back(foot,T,pose_cov);
        for (int corner=0; corner<4; ++corner) {
            Eigen::Matrix4d pose=T;
            pose.topRightCorner<3,1>()+=corners[corner];
            Matrix6d covariance=Matrix6d::Zero();
            covariance.bottomRightCorner<3,3>()=C.block<3,3>(3*corner,3*corner);
            const int id=4*foot+corner;
            result.points.emplace_back(id,pose,covariance);
            for (int previous=0; previous<corner; ++previous)
                result.point_cross[{id,4*foot+previous}]=C.block<3,3>(3*corner,3*previous);
        }
    }
    return result;
}
}
