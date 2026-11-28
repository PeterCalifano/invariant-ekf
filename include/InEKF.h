/* ----------------------------------------------------------------------------
 * Copyright 2018, Ross Hartley
 * All Rights Reserved
 * See LICENSE for the license information
 * -------------------------------------------------------------------------- */

/**
 *  @file   InEKF.h
 *  @author Ross Hartley
 *  @brief  Header file for Invariant EKF 
 *  @date   September 25, 2018
 **/

#ifndef INEKF_H
#define INEKF_H 
#include <Eigen/Dense>
#include <unsupported/Eigen/MatrixFunctions>
#include <iostream>
#include <vector>
#include <map>
#include <algorithm>
#include "RobotState.h"
#include "NoiseParams.h"
#include "LieGroup.h"
#include "Observations.h"

namespace inekf {

enum ErrorType {LeftInvariant, RightInvariant};

template<ContactModel Model>
class BasicInEKF {
    
    public:


    /// @name Constructors
    /// @{
        /**
         * Default Constructor. Initializes the filter with default state (identity rotation, zero velocity, zero position) and noise parameters.
         * No contacts, prior landmarks, or magnetic field is set.
         */
        BasicInEKF();
        /**
         * Initialize filter with noise parameters. Initializes the state to
         * the default (identity rotation, zero velocity, zero position).
         * @param params: The noise parameters to be assigned.
         */
        BasicInEKF(BasicNoiseParams<Model> params);
        /**
         * Initialize filter with state. Initializes the noise parameters to
         * the default.
         * @param state: The state to be assigned.
         */
        BasicInEKF(BasicRobotState<Model> state);
        /**
         * Initialize filter with state and noise parameters.
         * @param state: The state to be assigned.
         * @param params: The noise parameters to be assigned.
         */        
        BasicInEKF(BasicRobotState<Model> state, BasicNoiseParams<Model> params);
        /**
         * Initialize filter with state, noise, and error type.
         * @param state: The state to be assigned.
         * @param params: The noise parameters to be assigned.
         * @param error_type: The type of invariant error to be used (affects covariance).
         */       
        BasicInEKF(BasicRobotState<Model> state, BasicNoiseParams<Model> params, ErrorType error_type);
        /**
         * Initialize filter with state, noise, and a custom gravity vector.
         * @param state: The state to be assigned.
         * @param params: The noise parameters to be assigned.
         * @param gravity: Gravity vector in the world frame (z-up), overriding the default (0,0,-9.81).
         */
        BasicInEKF(BasicRobotState<Model> state, BasicNoiseParams<Model> params, Eigen::Vector3d gravity);
    /// @}


    /// @name Getters
    /// @{
        /**
         * Gets the current error type.
         */
        ErrorType getErrorType() const;
        /**
         * Gets the current state estimate.
         */
        BasicRobotState<Model> getState() const;
        /**
         * Gets the current noise parameters.
         */
        BasicNoiseParams<Model> getNoiseParams() const;
        /**
         * Gets the Kalman gain.
         */
        Eigen::MatrixXd getKalmanGain() const;
	 /**
         * Gets the Adjoint matrix.
         */
        Eigen::MatrixXd getAdjoint_SEK3(const BasicRobotState<Model>& state) const;
        /**
         * Gets the innovation.
         */
        Eigen::VectorXd getInnovation() const;
        /**
         * Gets the residual.
         */
        Eigen::VectorXd getResidual() const;
        /**
         * Gets the filter's current contact states.
         * @return  map of contact ID and bool that indicates if contact is registed
         */
        std::map<int,bool> getContacts() const;
        /**
         * Gets the current estimated contact positions.
         * @return  map of contact ID and associated index in the state matrix X
         */
        std::map<int,int> getEstimatedContactPositions() const;

        /**
         * Gets the filter's prior landmarks.
         * @return  map of prior landmark ID and position (as a Eigen::Vector3d)
         */
        mapIntVector3d getPriorLandmarks() const;
        /**
         * Gets the filter's estimated landmarks.
         * @return  map of landmark ID and associated index in the state matrix X
         */
        std::map<int,int> getEstimatedLandmarks() const;
        /**
         * Gets the filter's set magnetic field.
         * @return  magnetic field in world frame
         */
        Eigen::Vector3d getMagneticField() const;
    /// @}


    /// @name Setters
    /// @{
        /**
         * Sets the current state estimate
         * @param state: The state estimate to be assigned.
         */
        void setState(BasicRobotState<Model> state);
        /**
         * Sets the current noise parameters
         * @param params: The noise parameters to be assigned.
         */
        void setNoiseParams(BasicNoiseParams<Model> params);
        /**
         * Sets the filter's current contact state.
         * @param contacts: A vector of contact ID and indicator pairs. A true indicator means contact is detected.
         */
        void setContacts(std::vector<std::pair<int,bool> > contacts);
        /**
         * Sets the filter's prior landmarks.
         * @param prior_landmarks: A map of prior landmark IDs and associated position in the world frame.
         */
        void setPriorLandmarks(const mapIntVector3d& prior_landmarks);
        /** TODO: Sets magnetic field for untested magnetometer measurement */
        void setMagneticField(Eigen::Vector3d& true_magnetic_field);
    /// @}


    /// @name Basic Utilities
    /// @{
        /**
         * Resets the filter
         * Initializes state matrix to identity, removes all augmented states, and assigns default noise parameters.
         */
        void clear();
        /**
         * Removes a single landmark from the filter's prior landmark set.
         * @param landmark_id: The ID for the landmark to remove.
         */
        void RemovePriorLandmarks(const int landmark_id);
        /**
         * Removes a set of landmarks from the filter's prior landmark set.
         * @param landmark_ids: A vector of IDs for the landmarks to remove.
         */
        void RemovePriorLandmarks(const std::vector<int> landmark_ids);
        /**
         * Removes a single landmark from the filter's estimated landmark set.
         * @param landmark_id: The ID for the landmark to remove.
         */
        void RemoveLandmarks(const int landmark_id);
        /**
         * Removes a set of landmarks from the filter's estimated landmark set.
         * @param landmark_ids: A vector of IDs for the landmarks to remove.
         */
        void RemoveLandmarks(const std::vector<int> landmark_ids);
        /**
         * Keeps a set of landmarks from the filter's estimated landmark set.
         * @param landmark_ids: A vector of IDs for the landmarks to keep.
         */
        void KeepLandmarks(const std::vector<int> landmark_ids);
    /// @}


    /// @name Propagation and Correction Methods
    /// @{
        /**
         * Propagates the estimated state mean and covariance forward using inertial measurements. 
         * All landmarks positions are assumed to be static.
         * All contacts velocities are assumed to be zero + Gaussian noise.
         * Uses the selected invariant error coordinates. The contact model is a compile-time type.
         * @param imu: 6x1 vector containing stacked angular velocity and linear acceleration measurements
         * @param dt: double indicating how long to integrate the inertial measurements for
         */
        void Propagate(const Eigen::Matrix<double,6,1>& imu, double dt);
        /** 
         * Computes the residual between the updated state estimate and the measured forward kinematics between the IMU and a set of contact frames.
         * @param measured_kinematics: the measured kinematics containing the contact id, relative pose measurement in the IMU frame, and covariance
         */
        Eigen::VectorXd ComputeResidual(const vectorKinematics& measured_kinematics) requires std::same_as<Model, PointContactModel>;
        /** 
         * Corrects the state estimate using the measured forward kinematics between the IMU and a set of contact frames.
         * If contact is indicated but not included in the state, the state is augmented to include the estimated contact position.
         * If contact is not indicated but is included in the state, the contact position is marginalized out of the state. 
         * This is a right-invariant measurement model. Example usage can be found in @include kinematics.cpp
         * @param measured_kinematics: the measured kinematics containing the contact id, relative pose measurement in the IMU frame, and covariance
         */
        void CorrectKinematics(const vectorKinematics& measured_kinematics) requires std::same_as<Model, PointContactModel>;
        /**
         * Correlated-covariance overload of CorrectKinematics.
         *
         * Identical to the single-argument version, but additionally accepts
         * off-diagonal cross-covariance blocks between distinct contacts. This
         * lets several contact points that are reconstructed from the same leg
         * forward kinematics (e.g. the four corners of one rigid foot) enter as
         * one correlated measurement instead of being treated as independent.
         *
         * The block-diagonal measurement noise N built by the single-argument
         * version reads only each contact's own 3x3 position covariance; this
         * overload fills the cross blocks of N as well.
         *
         * @param measured_kinematics  the per-contact relative pose measurements
         *        and their 6x6 covariances (same as the single-argument version).
         * @param cross_covariances  3x3 cross-covariance blocks keyed by a pair
         *        of contact IDs. The entry under key {i, j} is Cov(meas_i, meas_j)
         *        expressed in the IMU frame (same frame/convention as the
         *        translation block Kinematics::covariance.block<3,3>(3,3)). The
         *        reverse pair is inferred by transposition, so providing either
         *        {i, j} or {j, i} is sufficient. Pairs that are absent, or that
         *        reference an inactive or unknown contact, contribute zero.
         *        Cross terms apply to correction, joint contact initialization,
         *        and mixed correction/initialization in this call. Measurements
         *        must be independent of the prior state and previous calls.
         *        The complete supplied measurement covariance must be finite,
         *        symmetric, and positive semidefinite; the innovation covariance
         *        must be positive definite (add a justified independent noise
         *        floor when rigidly related points would make it singular).
         *        An empty map reproduces the single-argument behavior.
         * @throws std::invalid_argument if both pair orientations disagree.
         * @throws std::runtime_error if the innovation is not positive definite.
         */
        void CorrectKinematics(const vectorKinematics& measured_kinematics,
                               const std::map<std::pair<int,int>, Eigen::Matrix3d>& cross_covariances) requires std::same_as<Model, PointContactModel>;
        /**
         * Corrects the state estimate using the measured position between a set of contact frames and the IMU.
         * If the landmark is not included in the state, the state is augmented to include the estimated landmark position. 
         * This is a right-invariant measurement model.
         * @param measured_landmarks: the measured landmarks containing the contact id, relative position measurement in the IMU frame, and covariance
         */
        void CorrectLandmarks(const vectorLandmarks& measured_landmarks);

        /** TODO: Untested magnetometer measurement*/
        void CorrectMagnetometer(const Eigen::Vector3d& measured_magnetic_field, const Eigen::Matrix3d& covariance);
        /** TODO: Untested GPS measurement*/
        void CorrectPosition(const Eigen::Vector3d& measured_position, const Eigen::Matrix3d& covariance, const Eigen::Vector3d& indices);
        /** TODO: Untested contact position measurement*/
        void CorrectContactPosition(const int id, const Eigen::Vector3d& measured_contact_position, const Eigen::Matrix3d& covariance, const Eigen::Vector3d& indices);
        /**
         * Batched version of CorrectContactPosition — stacks all active contact constraints into a single
         * CorrectRightInvariant call, reducing the Joseph-form covariance update from O(n * dimP^3) to O(dimP^3).
         * @param ids: vector of contact IDs to constrain
         * @param measured_contact_position: desired world-frame position (e.g. {0,0,0} for ground plane)
         * @param covariance: 3x3 measurement covariance (same for all contacts)
         * @param indices: axis selector (e.g. {0,0,1} for z-only)
         */
        void CorrectContactPositionBatched(const std::vector<int>& ids, const Eigen::Vector3d& measured_contact_position, const Eigen::Matrix3d& covariance, const Eigen::Vector3d& indices);
    /// @} 

    /** @example kinematics.cpp
     * Testing
     */

        /** Return pose innovations -Log(T_WF^-1 T_WI Z_IF) for active known feet. */
        Eigen::VectorXd ComputeResidual(const vectorPoseKinematics& measurements) const
            requires std::same_as<Model, PoseContactModel>;
        /** Correct/initialize joint foot poses with right-local [translation; rotation] FK noise.
         * Cross blocks are Cov(n_i,n_j) in the two foot frames. Touchdown is used once.
         * False contact flags remove complete pose states even for an empty batch.
         * Invalid inputs, singular innovations and the pi log branch fail atomically.
         * See doc/pose-contact-math.md for tangent and covariance conventions.
         */
        void CorrectKinematics(const vectorPoseKinematics& measurements,
                               const std::map<std::pair<int,int>, Matrix6d>& cross_covariances = {})
            requires std::same_as<Model, PoseContactModel>;
        /** Return world foot poses; their uncertainty remains in the full joint state. */
        std::map<int,Eigen::Matrix4d> getEstimatedContactPoses() const
            requires std::same_as<Model, PoseContactModel>;

    private:
        void initializeStateMetadata();
        void CorrectPoseBatch(const vectorPoseKinematics& measurements,
                              const std::map<std::pair<int,int>, Matrix6d>& cross_covariances)
            requires std::same_as<Model, PoseContactModel>;
        ErrorType error_type_ = ErrorType::LeftInvariant; 
        bool estimate_bias_ = true;  
        BasicRobotState<Model> state_;
        BasicNoiseParams<Model> noise_params_;
        const Eigen::Vector3d g_; // Gravity vector in world frame (z-up)
        std::map<int,bool> contacts_;
        std::map<int,int> estimated_contact_positions_;
        mapIntVector3d prior_landmarks_;
        std::map<int,int> estimated_landmarks_;
        Eigen::Vector3d magnetic_field_;
        Eigen::MatrixXd K_;
        Eigen::VectorXd Z_; // innovation
        Eigen::VectorXd Y_; // residual

        Eigen::MatrixXd StateTransitionMatrix(const Eigen::Vector3d& w, const Eigen::Vector3d& a,
                                             double dt, const Eigen::Matrix3d& G0,
                                             const Eigen::Matrix3d& G1, const Eigen::Matrix3d& G2);
        Eigen::MatrixXd DiscreteNoiseMatrix(Eigen::MatrixXd& Phi, double dt);

        // Corrects state using invariant observation models
        void CorrectRightInvariant(const Observation& obs);
        void CorrectLeftInvariant(const Observation& obs);
        void CorrectRightInvariant(const Eigen::MatrixXd& Z, const Eigen::MatrixXd& H, const Eigen::MatrixXd& N,
                                   const Eigen::MatrixXd& state_noise_cross = Eigen::MatrixXd(),
                                   bool covariance_is_right = false);
        void CorrectLeftInvariant(const Eigen::MatrixXd& Z, const Eigen::MatrixXd& H, const Eigen::MatrixXd& N);
        // void CorrectFullState(const Observation& obs); // TODO
};

using InEKF = BasicInEKF<PointContactModel>;
using PoseInEKF = BasicInEKF<PoseContactModel>;
extern template class BasicInEKF<PointContactModel>;
extern template class BasicInEKF<PoseContactModel>;
} // end inekf namespace
#endif 
