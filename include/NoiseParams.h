/* ----------------------------------------------------------------------------
 * Copyright 2018, Ross Hartley
 * All Rights Reserved
 * See LICENSE for the license information
 * -------------------------------------------------------------------------- */

/**
 *  @file   NoiseParams.h
 *  @author Ross Hartley
 *  @brief  Header file for Invariant EKF noise parameter class
 *  @date   September 25, 2018
 **/
#ifndef NOISEPARAMS_H
#define NOISEPARAMS_H 
#include <Eigen/Dense>
#include "ContactModels.h"
#include <iostream>

namespace inekf {

template<ContactModel Model>
class BasicNoiseParams {

    public:
        using ContactCovariance = Eigen::Matrix<double, Model::dimension, Model::dimension>;
        BasicNoiseParams();

        void setGyroscopeNoise(double std);
        void setGyroscopeNoise(const Eigen::Vector3d& std);
        void setGyroscopeNoise(const Eigen::Matrix3d& cov);

        void setAccelerometerNoise(double std);
        void setAccelerometerNoise(const Eigen::Vector3d& std);
        void setAccelerometerNoise(const Eigen::Matrix3d& cov);  

        void setGyroscopeBiasNoise(double std);
        void setGyroscopeBiasNoise(const Eigen::Vector3d& std);
        void setGyroscopeBiasNoise(const Eigen::Matrix3d& cov);

        void setAccelerometerBiasNoise(double std);
        void setAccelerometerBiasNoise(const Eigen::Vector3d& std);
        void setAccelerometerBiasNoise(const Eigen::Matrix3d& cov);  

        void setContactNoise(double std) requires std::same_as<Model, PointContactModel>;
        void setContactNoise(const Eigen::Vector3d& std) requires std::same_as<Model, PointContactModel>;
        void setContactNoise(const ContactCovariance& cov);

        Eigen::Matrix3d getGyroscopeCov() const;
        Eigen::Matrix3d getAccelerometerCov() const;
        Eigen::Matrix3d getGyroscopeBiasCov() const;
        Eigen::Matrix3d getAccelerometerBiasCov() const;
        ContactCovariance getContactCov() const;

        friend std::ostream& operator<<(std::ostream& os, const BasicNoiseParams& p) {
            return os << "--------- Noise Params -------------\n"
                      << "Gyroscope Covariance:\n" << p.Qg_ << '\n'
                      << "Accelerometer Covariance:\n" << p.Qa_ << '\n'
                      << "Gyroscope Bias Covariance:\n" << p.Qbg_ << '\n'
                      << "Accelerometer Bias Covariance:\n" << p.Qba_ << '\n'
                      << "Contact Covariance:\n" << p.Qc_ << '\n'
                      << "-----------------------------------\n";
        }

    private:
        Eigen::Matrix3d Qg_;
        Eigen::Matrix3d Qa_;
        Eigen::Matrix3d Qbg_;
        Eigen::Matrix3d Qba_;
        ContactCovariance Qc_;
};

using NoiseParams = BasicNoiseParams<PointContactModel>;
using PoseNoiseParams = BasicNoiseParams<PoseContactModel>;
extern template class BasicNoiseParams<PointContactModel>;
extern template class BasicNoiseParams<PoseContactModel>;
} // end inekf namespace
#endif 
