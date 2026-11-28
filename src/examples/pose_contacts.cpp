#include "InEKF.h"
#include <iostream>

int main() {
    // Point and pose filters are distinct compile-time specializations.
    inekf::PoseRobotState state;
    inekf::PoseNoiseParams noise; // static feet: zero contact process density
    inekf::PoseInEKF filter(state,noise,inekf::RightInvariant);
    filter.setContacts({{0,true},{1,true}});
    inekf::vectorPoseKinematics feet;
    for (int id=0; id<2; ++id) {
        Eigen::Matrix4d T_IF=Eigen::Matrix4d::Identity();
        T_IF.topRightCorner<3,1>()=Eigen::Vector3d(0,id ? -0.1 : 0.1,-0.5);
        // Illustrative covariance only: translation [m^2], rotation [rad^2],
        // ordered [translation; rotation] in right-local foot coordinates.
        inekf::Matrix6d covariance=inekf::Matrix6d::Zero();
        covariance.topLeftCorner<3,3>()=1e-4*Eigen::Matrix3d::Identity();
        covariance.bottomRightCorner<3,3>()=4e-4*Eigen::Matrix3d::Identity();
        feet.emplace_back(id,T_IF,covariance);
    }
    filter.CorrectKinematics(feet); // touchdown augments; it is not corrected twice
    Eigen::Matrix<double,6,1> imu;
    imu << 0,0,0,0,0,9.81;
    filter.Propagate(imu,0.001);
    filter.CorrectKinematics(feet);
    const auto snapshot=filter.getState();
    std::cout<<"Joint covariance dimension: "<<snapshot.dimP()<<'\n';
    std::cout<<"Left world-foot pose:\n"<<snapshot.getContactPose(0)<<'\n';
    filter.setContacts({{0,false}});
    filter.CorrectKinematics({}); // remove six coordinates without inactive FK
}
