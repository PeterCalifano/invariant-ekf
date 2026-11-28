/* ----------------------------------------------------------------------------
 * Copyright 2018, Ross Hartley <m.ross.hartley@gmail.com>
 * All Rights Reserved
 * See LICENSE for the license information
 * -------------------------------------------------------------------------- */

/**
 *  @file   NoiseParams.cpp
 *  @author Ross Hartley
 *  @brief  Source file for Invariant EKF noise parameter class
 *  @date   September 25, 2018
 **/

#include "NoiseParams.h"
#include <stdexcept>

namespace inekf {

using namespace std;

// ------------ NoiseParams -------------
// Default Constructor
template<ContactModel Model>
BasicNoiseParams<Model>::BasicNoiseParams() {
    setGyroscopeNoise(0.01);
    setAccelerometerNoise(0.1);
    setGyroscopeBiasNoise(0.00001);
    setAccelerometerBiasNoise(0.0001);
    if constexpr (std::same_as<Model, PointContactModel>) setContactNoise(0.1);
    else Qc_.setZero();
}

template<ContactModel Model>
void BasicNoiseParams<Model>::setGyroscopeNoise(double std) { Qg_ = std*std*Eigen::Matrix3d::Identity(); }
template<ContactModel Model>
void BasicNoiseParams<Model>::setGyroscopeNoise(const Eigen::Vector3d& std) { Qg_ << std(0)*std(0),0,0, 0,std(1)*std(1),0, 0,0,std(2)*std(2); }
template<ContactModel Model>
void BasicNoiseParams<Model>::setGyroscopeNoise(const Eigen::Matrix3d& cov) { Qg_ = cov; }

template<ContactModel Model>
void BasicNoiseParams<Model>::setAccelerometerNoise(double std) { Qa_ = std*std*Eigen::Matrix3d::Identity(); }
template<ContactModel Model>
void BasicNoiseParams<Model>::setAccelerometerNoise(const Eigen::Vector3d& std) { Qa_ << std(0)*std(0),0,0, 0,std(1)*std(1),0, 0,0,std(2)*std(2); }
template<ContactModel Model>
void BasicNoiseParams<Model>::setAccelerometerNoise(const Eigen::Matrix3d& cov) { Qa_ = cov; }

template<ContactModel Model>
void BasicNoiseParams<Model>::setGyroscopeBiasNoise(double std) { Qbg_ = std*std*Eigen::Matrix3d::Identity(); }
template<ContactModel Model>
void BasicNoiseParams<Model>::setGyroscopeBiasNoise(const Eigen::Vector3d& std) { Qbg_ << std(0)*std(0),0,0, 0,std(1)*std(1),0, 0,0,std(2)*std(2); }
template<ContactModel Model>
void BasicNoiseParams<Model>::setGyroscopeBiasNoise(const Eigen::Matrix3d& cov) { Qbg_ = cov; }

template<ContactModel Model>
void BasicNoiseParams<Model>::setAccelerometerBiasNoise(double std) { Qba_ = std*std*Eigen::Matrix3d::Identity(); }
template<ContactModel Model>
void BasicNoiseParams<Model>::setAccelerometerBiasNoise(const Eigen::Vector3d& std) { Qba_ << std(0)*std(0),0,0, 0,std(1)*std(1),0, 0,0,std(2)*std(2); }
template<ContactModel Model>
void BasicNoiseParams<Model>::setAccelerometerBiasNoise(const Eigen::Matrix3d& cov) { Qba_ = cov; }

template<ContactModel Model>
void BasicNoiseParams<Model>::setContactNoise(double std) requires std::same_as<Model, PointContactModel> { Qc_ = std*std*Eigen::Matrix3d::Identity(); }
template<ContactModel Model>
void BasicNoiseParams<Model>::setContactNoise(const Eigen::Vector3d& std) requires std::same_as<Model, PointContactModel> { Qc_ << std(0)*std(0),0,0, 0,std(1)*std(1),0, 0,0,std(2)*std(2); }
template<ContactModel Model>
void BasicNoiseParams<Model>::setContactNoise(const ContactCovariance& cov) {
    if constexpr (std::same_as<Model, PoseContactModel>) {
        if (!cov.allFinite() || !cov.isApprox(cov.transpose(), 1e-12))
            throw std::invalid_argument("pose process covariance must be finite and symmetric");
        Eigen::SelfAdjointEigenSolver<ContactCovariance> eigen(cov);
        if (eigen.info() != Eigen::Success || eigen.eigenvalues().minCoeff() < -1e-12*cov.norm())
            throw std::invalid_argument("pose process covariance must be positive semidefinite");
    }
    Qc_ = cov;
}

template<ContactModel Model>
Eigen::Matrix3d BasicNoiseParams<Model>::getGyroscopeCov() const { return Qg_; }
template<ContactModel Model>
Eigen::Matrix3d BasicNoiseParams<Model>::getAccelerometerCov() const { return Qa_; }
template<ContactModel Model>
Eigen::Matrix3d BasicNoiseParams<Model>::getGyroscopeBiasCov() const { return Qbg_; }
template<ContactModel Model>
Eigen::Matrix3d BasicNoiseParams<Model>::getAccelerometerBiasCov() const { return Qba_; }
template<ContactModel Model>
typename BasicNoiseParams<Model>::ContactCovariance BasicNoiseParams<Model>::getContactCov() const { return Qc_; }


template class BasicNoiseParams<PointContactModel>;
template class BasicNoiseParams<PoseContactModel>;
} // end inekf namespace
