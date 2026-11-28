/* ----------------------------------------------------------------------------
 * Copyright 2018, Ross Hartley <m.ross.hartley@gmail.com>
 * All Rights Reserved 
 * See LICENSE for the license information
 * -------------------------------------------------------------------------- */

/**
 *  @file   RobotState.h
 *  @author Ross Hartley
 *  @brief  Source file for typed invariant state
 *  @date   September 25, 2018
 **/

#include "RobotState.h"
#include "LieGroup.h"
#include <stdexcept>
#include <vector>

namespace inekf {

using namespace std;

// Default constructor
template<ContactModel Model>
BasicRobotState<Model>::BasicRobotState() :
    X_(Eigen::MatrixXd::Identity(5,5)), Theta_(Eigen::MatrixXd::Zero(6,1)), P_(Eigen::MatrixXd::Identity(15,15)) {}
// Initialize with X
template<ContactModel Model>
BasicRobotState<Model>::BasicRobotState(const Eigen::MatrixXd& X) :
    X_(X), Theta_(Eigen::MatrixXd::Zero(6,1)) {
    P_ = Eigen::MatrixXd::Identity(3*this->dimX()+this->dimTheta()-6, 3*this->dimX()+this->dimTheta()-6);
}
// Initialize with X and Theta
template<ContactModel Model>
BasicRobotState<Model>::BasicRobotState(const Eigen::MatrixXd& X, const Eigen::VectorXd& Theta) :
    X_(X), Theta_(Theta) {
    P_ = Eigen::MatrixXd::Identity(3*this->dimX()+this->dimTheta()-6, 3*this->dimX()+this->dimTheta()-6);
}
// Initialize with X, Theta and P
template<ContactModel Model>
BasicRobotState<Model>::BasicRobotState(const Eigen::MatrixXd& X, const Eigen::VectorXd& Theta, const Eigen::MatrixXd& P) :
    X_(X), Theta_(Theta), P_(P) {}
// TODO: error checking to make sure dimensions are correct and supported

template<ContactModel Model>
const Eigen::MatrixXd BasicRobotState<Model>::getX() const { return X_; }
template<ContactModel Model>
const Eigen::VectorXd BasicRobotState<Model>::getTheta() const { return Theta_; }
template<ContactModel Model>
const Eigen::MatrixXd BasicRobotState<Model>::getP() const { return P_; }
template<ContactModel Model>
const Eigen::Matrix3d BasicRobotState<Model>::getRotation() const { return X_.block<3,3>(0,0); }
template<ContactModel Model>
const Eigen::Vector3d BasicRobotState<Model>::getVelocity() const { return X_.block<3,1>(0,3); }
template<ContactModel Model>
const Eigen::Vector3d BasicRobotState<Model>::getPosition() const { return X_.block<3,1>(0,4); }
template<ContactModel Model>
const Eigen::Vector3d BasicRobotState<Model>::getVector(int index) const { return X_.block<3,1>(0,index); }

template<ContactModel Model>
const Eigen::Vector3d BasicRobotState<Model>::getGyroscopeBias() const { return Theta_.head(3); }
template<ContactModel Model>
const Eigen::Vector3d BasicRobotState<Model>::getAccelerometerBias() const { return Theta_.tail(3); }

template<ContactModel Model>
const Eigen::Matrix3d BasicRobotState<Model>::getRotationCovariance() const { return P_.block<3,3>(0,0); }
template<ContactModel Model>
const Eigen::Matrix3d BasicRobotState<Model>::getVelocityCovariance() const { return P_.block<3,3>(3,3); }
template<ContactModel Model>
const Eigen::Matrix3d BasicRobotState<Model>::getPositionCovariance() const { return P_.block<3,3>(6,6); }
template<ContactModel Model>
const Eigen::Matrix3d BasicRobotState<Model>::getGyroscopeBiasCovariance() const { return P_.block<3,3>(P_.rows()-6,P_.rows()-6); }
template<ContactModel Model>
const Eigen::Matrix3d BasicRobotState<Model>::getAccelerometerBiasCovariance() const { return P_.block<3,3>(P_.rows()-3,P_.rows()-3); }

template<ContactModel Model>
const int BasicRobotState<Model>::dimX() const { return X_.cols(); }
template<ContactModel Model>
const int BasicRobotState<Model>::dimTheta() const {return Theta_.rows();}
template<ContactModel Model>
const int BasicRobotState<Model>::dimP() const { return P_.cols(); }


template<ContactModel Model>
const StateType BasicRobotState<Model>::getStateType() const { return state_type_; }

template<ContactModel Model>
const Eigen::MatrixXd BasicRobotState<Model>::getWorldX() const {
    if (state_type_ == StateType::WorldCentric) {
        return this->getX();
    } else {
        return this->Xinv();
    }
}
template<ContactModel Model>
const Eigen::Matrix3d BasicRobotState<Model>::getWorldRotation() const {
    if (state_type_ == StateType::WorldCentric) {
        return this->getRotation();
    } else {
        return this->getRotation().transpose();
    }
}
template<ContactModel Model>
const Eigen::Vector3d BasicRobotState<Model>::getWorldVelocity() const {
    if (state_type_ == StateType::WorldCentric) {
        return this->getVelocity();
    } else {
        return -this->getRotation().transpose()*this->getVelocity();
    }
}
template<ContactModel Model>
const Eigen::Vector3d BasicRobotState<Model>::getWorldPosition() const {
    if (state_type_ == StateType::WorldCentric) {
        return this->getPosition();
    } else {
        return -this->getRotation().transpose()*this->getPosition();
    }
}

template<ContactModel Model>
const Eigen::MatrixXd BasicRobotState<Model>::getBodyX() const {
    if (state_type_ == StateType::BodyCentric) {
        return this->getX();
    } else {
        return this->Xinv();
    }
}

template<ContactModel Model>
const Eigen::Matrix3d BasicRobotState<Model>::getBodyRotation() const {
    if (state_type_ == StateType::BodyCentric) {
        return this->getRotation();
    } else {
        return this->getRotation().transpose();
    }
}

template<ContactModel Model>
const Eigen::Vector3d BasicRobotState<Model>::getBodyVelocity() const {
    if (state_type_ == StateType::BodyCentric) {
        return this->getVelocity();
    } else {
        return -this->getRotation().transpose()*this->getVelocity();
    }
}

template<ContactModel Model>
const Eigen::Vector3d BasicRobotState<Model>::getBodyPosition() const {
    if (state_type_ == StateType::BodyCentric) {
        return this->getPosition();
    } else {
        return -this->getRotation().transpose()*this->getPosition();
    }
}


template<ContactModel Model>
void BasicRobotState<Model>::setX(const Eigen::MatrixXd& X) { X_ = X; }
template<ContactModel Model>
void BasicRobotState<Model>::setTheta(const Eigen::VectorXd& Theta) { Theta_ = Theta; }
template<ContactModel Model>
void BasicRobotState<Model>::setP(const Eigen::MatrixXd& P) { P_ = P; }
template<ContactModel Model>
void BasicRobotState<Model>::setRotation(const Eigen::Matrix3d& R) { X_.block<3,3>(0,0) = R; }
template<ContactModel Model>
void BasicRobotState<Model>::setVelocity(const Eigen::Vector3d& v) { X_.block<3,1>(0,3) = v; }
template<ContactModel Model>
void BasicRobotState<Model>::setPosition(const Eigen::Vector3d& p) { X_.block<3,1>(0,4) = p; }
template<ContactModel Model>
void BasicRobotState<Model>::setGyroscopeBias(const Eigen::Vector3d& bg) { Theta_.head(3) = bg; }
template<ContactModel Model>
void BasicRobotState<Model>::setAccelerometerBias(const Eigen::Vector3d& ba) { Theta_.tail(3) = ba; }
template<ContactModel Model>
void BasicRobotState<Model>::setRotationCovariance(const Eigen::Matrix3d& cov) { P_.block<3,3>(0,0) = cov; }
template<ContactModel Model>
void BasicRobotState<Model>::setVelocityCovariance(const Eigen::Matrix3d& cov) { P_.block<3,3>(3,3) = cov; }
template<ContactModel Model>
void BasicRobotState<Model>::setPositionCovariance(const Eigen::Matrix3d& cov) { P_.block<3,3>(6,6) = cov; }
template<ContactModel Model>
void BasicRobotState<Model>::setGyroscopeBiasCovariance(const Eigen::Matrix3d& cov) { P_.block<3,3>(P_.rows()-6,P_.rows()-6) = cov; }
template<ContactModel Model>
void BasicRobotState<Model>::setAccelerometerBiasCovariance(const Eigen::Matrix3d& cov) { P_.block<3,3>(P_.rows()-3,P_.rows()-3) = cov; }

template<ContactModel Model>
void BasicRobotState<Model>::copyDiagX(int n, Eigen::MatrixXd& BigX) const {
    int dimX = this->dimX();
    for(int i=0; i<n; ++i) {
        int startIndex = BigX.rows();
        BigX.conservativeResize(startIndex + dimX, startIndex + dimX);
        BigX.block(startIndex,0,dimX,startIndex) = Eigen::MatrixXd::Zero(dimX,startIndex);
        BigX.block(0,startIndex,startIndex,dimX) = Eigen::MatrixXd::Zero(startIndex,dimX);
        BigX.block(startIndex,startIndex,dimX,dimX) = X_;
    }
    return;
}

template<ContactModel Model>
void BasicRobotState<Model>::copyDiagXinv(int n, Eigen::MatrixXd& BigXinv) const {
    int dimX = this->dimX();
    Eigen::MatrixXd Xinv = this->Xinv();
    for(int i=0; i<n; ++i) {
        int startIndex = BigXinv.rows();
        BigXinv.conservativeResize(startIndex + dimX, startIndex + dimX);
        BigXinv.block(startIndex,0,dimX,startIndex) = Eigen::MatrixXd::Zero(dimX,startIndex);
        BigXinv.block(0,startIndex,startIndex,dimX) = Eigen::MatrixXd::Zero(startIndex,dimX);
        BigXinv.block(startIndex,startIndex,dimX,dimX) = Xinv;
    }
    return;
}

template<ContactModel Model>
const Eigen::MatrixXd BasicRobotState<Model>::Xinv() const {
    int dimX = this->dimX();
    Eigen::MatrixXd Xinv = Eigen::MatrixXd::Identity(dimX,dimX);
    Eigen::Matrix3d RT = X_.block<3,3>(0,0).transpose();
    Xinv.block<3,3>(0,0) = RT;
    for(int i=3; i<dimX; ++i) {
        Xinv.block<3,1>(0,i) = -RT*X_.block<3,1>(0,i);
    }
    return Xinv;
}



template<ContactModel Model>
int BasicRobotState<Model>::covarianceIndex(int column) const {
    if (column < 3 || column >= dimX()) throw std::out_of_range("invalid feature column");
    int offset = 3*(column-2);
    if constexpr (std::same_as<Model, PoseContactModel>) {
        for (const auto& rotation : contact_storage_.rotations) {
            if (rotation.first >= column) break;
            offset += 3;
        }
    }
    return offset;
}

template<ContactModel Model>
int BasicRobotState<Model>::featureDimension(int column) const {
    if constexpr (std::same_as<Model, PoseContactModel>)
        if (contact_storage_.rotations.count(column)) return 6;
    return 3;
}

template<ContactModel Model>
Eigen::MatrixXd BasicRobotState<Model>::groupAdjoint(bool inverse) const {
    const Eigen::MatrixXd compact = Adjoint_SEK3(inverse ? Xinv() : X_);
    Eigen::MatrixXd result = Eigen::MatrixXd::Identity(dimP(),dimP());
    if constexpr (std::same_as<Model, PointContactModel>) {
        result.topLeftCorner(compact.rows(),compact.cols()) = compact;
    } else {
        std::vector<int> indices;
        for (int i=0; i<9; ++i) indices.push_back(i);
        for (int c=5; c<dimX(); ++c)
            for (int k=0; k<3; ++k) indices.push_back(covarianceIndex(c)+k);
        for (int i=0; i<compact.rows(); ++i)
            for (int j=0; j<compact.cols(); ++j) result(indices[i],indices[j]) = compact(i,j);
        for (const auto& [column, rotation] : contact_storage_.rotations) {
            const int offset = covarianceIndex(column)+3;
            if (inverse) result.block<3,3>(offset,offset) = rotation.transpose();
            else result.block<3,3>(offset,offset) = rotation;
        }
    }
    return result;
}

template<ContactModel Model>
void BasicRobotState<Model>::retract(const Eigen::VectorXd& delta, bool right_invariant) {
    if (delta.rows() != dimP()) throw std::invalid_argument("incorrect error dimension");
    Eigen::VectorXd compact(3*(dimX()-2));
    if constexpr (std::same_as<Model, PointContactModel>) compact = delta.head(compact.rows());
    else {
        compact.head(9) = delta.head(9);
        for (int c=5; c<dimX(); ++c) compact.segment<3>(3*(c-2)) = delta.segment<3>(covarianceIndex(c));
        for (auto& [column, rotation] : contact_storage_.rotations) {
            const Eigen::Matrix3d increment = Exp_SO3(delta.segment<3>(covarianceIndex(column)+3));
            if (right_invariant) rotation = (increment*rotation).eval();
            else rotation = (rotation*increment).eval();
        }
    }
    const Eigen::MatrixXd increment = Exp_SEK3(compact);
    if (right_invariant) X_ = (increment*X_).eval();
    else X_ = (X_*increment).eval();
    Theta_ += delta.tail(dimTheta());
}

template<ContactModel Model>
Eigen::Matrix3d BasicRobotState<Model>::getFeatureRotation(int column) const
    requires std::same_as<Model, PoseContactModel> {
    return contact_storage_.rotations.at(column);
}

template<ContactModel Model>
Eigen::Matrix4d BasicRobotState<Model>::getContactPose(int id) const
    requires std::same_as<Model, PoseContactModel> {
    const int column = contact_storage_.contacts.at(id);
    Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
    pose.topLeftCorner<3,3>() = contact_storage_.rotations.at(column);
    pose.topRightCorner<3,1>() = X_.block<3,1>(0,column);
    return pose;
}

template<ContactModel Model>
void BasicRobotState<Model>::setFeatureRotation(int column, const Eigen::Matrix3d& rotation)
    requires std::same_as<Model, PoseContactModel> {
    contact_storage_.rotations[column] = rotation;
}

template<ContactModel Model>
void BasicRobotState<Model>::removeFeatureMetadata(int column) {
    if constexpr (std::same_as<Model, PoseContactModel>) {
        std::map<int,Eigen::Matrix3d> rotations;
        for (const auto& [old_column, rotation] : contact_storage_.rotations)
            if (old_column != column) rotations[old_column-(old_column>column)] = rotation;
        contact_storage_.rotations = std::move(rotations);
        for (auto* ids : {&contact_storage_.contacts, &contact_storage_.landmarks}) {
            for (auto it=ids->begin(); it!=ids->end();) {
                if (it->second == column) it = ids->erase(it);
                else { if (it->second > column) --it->second; ++it; }
            }
        }
    }
}

template<ContactModel Model>
void BasicRobotState<Model>::setFeatureIds(const std::map<int,int>& contacts, const std::map<int,int>& landmarks)
    requires std::same_as<Model, PoseContactModel> {
    contact_storage_.contacts = contacts;
    contact_storage_.landmarks = landmarks;
}

template<ContactModel Model>
const std::map<int,int>& BasicRobotState<Model>::contactIds() const
    requires std::same_as<Model, PoseContactModel> { return contact_storage_.contacts; }

template<ContactModel Model>
const std::map<int,int>& BasicRobotState<Model>::landmarkIds() const
    requires std::same_as<Model, PoseContactModel> { return contact_storage_.landmarks; }

template<ContactModel Model>
void BasicRobotState<Model>::validateLayout() const {
    if constexpr (std::same_as<Model, PoseContactModel>) {
        if (state_type_!=WorldCentric || dimX()<5 || X_.rows()!=dimX() || dimTheta()!=6 || !X_.allFinite() || !Theta_.allFinite() ||
            !X_.bottomRows(dimX()-3).isApprox(Eigen::MatrixXd::Identity(dimX(),dimX()).bottomRows(dimX()-3),1e-12))
            throw std::invalid_argument("invalid pose state matrix or bias layout");
        Eigen::Matrix4d base = Eigen::Matrix4d::Identity();
        base.topLeftCorner<3,3>() = getRotation();
        if (!IsSE3(base)) throw std::invalid_argument("invalid navigation rotation");
        const int expected = 3*(dimX()-2)+6+3*contact_storage_.rotations.size();
        if (P_.rows()!=expected || P_.cols()!=expected || !P_.allFinite() || !P_.isApprox(P_.transpose(),1e-12))
            throw std::invalid_argument("inconsistent pose covariance layout");
        std::vector<bool> occupied(dimX(),false);
        for (const auto& [id,column] : contact_storage_.contacts) {
            if (column<5 || column>=dimX() || occupied[column] || !contact_storage_.rotations.count(column))
                throw std::invalid_argument("inconsistent pose contact metadata");
            occupied[column] = true;
            base.topLeftCorner<3,3>() = contact_storage_.rotations.at(column);
            if (!IsSE3(base)) throw std::invalid_argument("invalid contact rotation");
        }
        if (contact_storage_.rotations.size()!=contact_storage_.contacts.size())
            throw std::invalid_argument("orphan pose orientation");
        for (const auto& [id,column] : contact_storage_.landmarks) {
            if (column<5 || column>=dimX() || occupied[column])
                throw std::invalid_argument("inconsistent landmark metadata");
            occupied[column] = true;
        }
        for (int c=5; c<dimX(); ++c) if (!occupied[c]) throw std::invalid_argument("unowned feature column");
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(P_);
        if (eigen.info()!=Eigen::Success || eigen.eigenvalues().minCoeff() < -1e-12*P_.norm())
            throw std::invalid_argument("pose covariance is not positive semidefinite");
    }
}

template class BasicRobotState<PointContactModel>;
template class BasicRobotState<PoseContactModel>;
} // end inekf namespace
