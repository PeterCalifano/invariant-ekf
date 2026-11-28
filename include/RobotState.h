/* ----------------------------------------------------------------------------
 * Copyright 2018, Ross Hartley
 * All Rights Reserved
 * See LICENSE for the license information
 * -------------------------------------------------------------------------- */

/**
 *  @file   RobotState.h
 *  @author Ross Hartley
 *  @brief  Header file for BasicRobotState
 *  @date   September 25, 2018
 **/

#ifndef ROBOTSTATE_H
#define ROBOTSTATE_H 
#include <Eigen/Dense>
#include "ContactModels.h"
#include <type_traits>
#include <iostream>

namespace inekf {

enum StateType {WorldCentric, BodyCentric};

template<ContactModel Model>
class BasicRobotState {

    public:
        BasicRobotState();
        BasicRobotState(const Eigen::MatrixXd& X);
        BasicRobotState(const Eigen::MatrixXd& X, const Eigen::VectorXd& Theta);
        BasicRobotState(const Eigen::MatrixXd& X, const Eigen::VectorXd& Theta, const Eigen::MatrixXd& P);

        const Eigen::MatrixXd getX() const;
        const Eigen::VectorXd getTheta() const;
        const Eigen::MatrixXd getP() const;
        const Eigen::Matrix3d getRotation() const;
        const Eigen::Vector3d getVelocity() const;
        const Eigen::Vector3d getPosition() const;
        const Eigen::Vector3d getVector(int id) const;
        const Eigen::Vector3d getGyroscopeBias() const;
        const Eigen::Vector3d getAccelerometerBias() const;
        const Eigen::Matrix3d getRotationCovariance() const;
        const Eigen::Matrix3d getVelocityCovariance() const;
        const Eigen::Matrix3d getPositionCovariance() const;
        const Eigen::Matrix3d getGyroscopeBiasCovariance() const;
        const Eigen::Matrix3d getAccelerometerBiasCovariance() const;
        const int dimX() const;
        const int dimTheta() const;
        const int dimP() const;
        const StateType getStateType() const;
        const Eigen::MatrixXd getWorldX() const;
        const Eigen::Matrix3d getWorldRotation() const;
        const Eigen::Vector3d getWorldVelocity() const;
        const Eigen::Vector3d getWorldPosition() const;
        const Eigen::MatrixXd getBodyX() const;
        const Eigen::Matrix3d getBodyRotation() const;
        const Eigen::Vector3d getBodyVelocity() const;
        const Eigen::Vector3d getBodyPosition() const;


        void setX(const Eigen::MatrixXd& X);
        void setP(const Eigen::MatrixXd& P);
        void setTheta(const Eigen::VectorXd& Theta);
        void setRotation(const Eigen::Matrix3d& R);
        void setVelocity(const Eigen::Vector3d& v);
        void setPosition(const Eigen::Vector3d& p);
        void setGyroscopeBias(const Eigen::Vector3d& bg);
        void setAccelerometerBias(const Eigen::Vector3d& ba);
        void setRotationCovariance(const Eigen::Matrix3d& cov);
        void setVelocityCovariance(const Eigen::Matrix3d& cov);
        void setPositionCovariance(const Eigen::Matrix3d& cov);
        void setGyroscopeBiasCovariance(const Eigen::Matrix3d& cov);
        void setAccelerometerBiasCovariance(const Eigen::Matrix3d& cov);
        void copyDiagX(int n, Eigen::MatrixXd& BigX) const;
        void copyDiagXinv(int n, Eigen::MatrixXd& BigXinv) const;

        const Eigen::MatrixXd Xinv() const;

        friend std::ostream& operator<<(std::ostream& os, const BasicRobotState& s) {
            return os << "--------- Robot State -------------\nX:\n" << s.X_
                      << "\nTheta:\n" << s.Theta_ << "\n-----------------------------------";
        }

        // Feature offsets address the full covariance, including pose rotations.
        int covarianceIndex(int column) const;
        int featureDimension(int column) const;
        Eigen::MatrixXd groupAdjoint(bool inverse = false) const;
        void retract(const Eigen::VectorXd& delta, bool right_invariant);
        Eigen::Matrix3d getFeatureRotation(int column) const requires std::same_as<Model, PoseContactModel>;
        Eigen::Matrix4d getContactPose(int id) const requires std::same_as<Model, PoseContactModel>;
        void setFeatureRotation(int column, const Eigen::Matrix3d& rotation) requires std::same_as<Model, PoseContactModel>;
        void removeFeatureMetadata(int column);
        void setFeatureIds(const std::map<int,int>& contacts, const std::map<int,int>& landmarks)
            requires std::same_as<Model, PoseContactModel>;
        const std::map<int,int>& contactIds() const requires std::same_as<Model, PoseContactModel>;
        const std::map<int,int>& landmarkIds() const requires std::same_as<Model, PoseContactModel>;
        void validateLayout() const;

    private:
        [[no_unique_address]] std::conditional_t<std::same_as<Model, PoseContactModel>,
            detail::PoseContactStorage, detail::EmptyContactStorage> contact_storage_;
        StateType state_type_ = StateType::WorldCentric; 
        Eigen::MatrixXd X_;
        Eigen::VectorXd Theta_;
        Eigen::MatrixXd P_;
};

using RobotState = BasicRobotState<PointContactModel>;
using PoseRobotState = BasicRobotState<PoseContactModel>;
extern template class BasicRobotState<PointContactModel>;
extern template class BasicRobotState<PoseContactModel>;

} // end inekf namespace
#endif 

