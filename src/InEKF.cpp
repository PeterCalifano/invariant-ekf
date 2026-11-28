/* ----------------------------------------------------------------------------
 * Copyright 2018, Ross Hartley <m.ross.hartley@gmail.com>
 * All Rights Reserved
 * See LICENSE for the license information
 * -------------------------------------------------------------------------- */

/**
 *  @file   InEKF.cpp
 *  @author Ross Hartley
 *  @brief  Source file for Invariant EKF 
 *  @date   September 25, 2018
 **/

#include "InEKF.h"
#include <stdexcept>

namespace inekf {

using namespace std;

void removeRowAndColumn(Eigen::MatrixXd& M, int index);
// Removes `count` consecutive rows and columns starting at `index`.
void removeRowAndColumn(Eigen::MatrixXd& M, int index, int count);

// Default constructor
template<ContactModel Model>
BasicInEKF<Model>::BasicInEKF() :
    g_((Eigen::VectorXd(3) << 0,0,-9.81).finished()), 
    magnetic_field_((Eigen::VectorXd(3) << 0,0,0).finished()) { initializeStateMetadata(); }

// Constructor with noise params
template<ContactModel Model>
BasicInEKF<Model>::BasicInEKF(BasicNoiseParams<Model> params) :
    g_((Eigen::VectorXd(3) << 0,0,-9.81).finished()), 
    magnetic_field_((Eigen::VectorXd(3) << std::cos(1.2049),0,std::sin(1.2049)).finished()), 
    noise_params_(params) { initializeStateMetadata(); }

// Constructor with initial state
template<ContactModel Model>
BasicInEKF<Model>::BasicInEKF(BasicRobotState<Model> state) :
    g_((Eigen::VectorXd(3) << 0,0,-9.81).finished()), 
    magnetic_field_((Eigen::VectorXd(3) << std::cos(1.2049),0,std::sin(1.2049)).finished()), 
    state_(state) { initializeStateMetadata(); }

// Constructor with initial state and noise params
template<ContactModel Model>
BasicInEKF<Model>::BasicInEKF(BasicRobotState<Model> state, BasicNoiseParams<Model> params) :
    g_((Eigen::VectorXd(3) << 0,0,-9.81).finished()), 
    magnetic_field_((Eigen::VectorXd(3) << std::cos(1.2049),0,std::sin(1.2049)).finished()), 
    state_(state), 
    noise_params_(params) { initializeStateMetadata(); }

// Constructor with initial state, noise params, and error type
template<ContactModel Model>
BasicInEKF<Model>::BasicInEKF(BasicRobotState<Model> state, BasicNoiseParams<Model> params, ErrorType error_type) :
    g_((Eigen::VectorXd(3) << 0,0,-9.81).finished()), 
    magnetic_field_((Eigen::VectorXd(3) << std::cos(1.2049),0,std::sin(1.2049)).finished()), 
    state_(state), 
    noise_params_(params), 
    error_type_(error_type) { initializeStateMetadata(); }

// Clear all data in the filter
template<ContactModel Model>
void BasicInEKF<Model>::clear() {
    state_ = BasicRobotState<Model>();
    noise_params_ = BasicNoiseParams<Model>();
    prior_landmarks_.clear();
    estimated_landmarks_.clear();
    contacts_.clear();
    estimated_contact_positions_.clear();
    K_.resize(0,0);
    Z_.resize(0);
    Y_.resize(0);
}

// Returns the robot's current error type
template<ContactModel Model>
ErrorType BasicInEKF<Model>::getErrorType() const { return error_type_; }

template<ContactModel Model>
BasicInEKF<Model>::BasicInEKF(BasicRobotState<Model> state, BasicNoiseParams<Model> params, Eigen::Vector3d gravity) : g_(gravity), state_(state), noise_params_(params), magnetic_field_(Eigen::Vector3d::Zero()) { initializeStateMetadata(); }

// Return robot's current state
template<ContactModel Model>
BasicRobotState<Model> BasicInEKF<Model>::getState() const {
    BasicRobotState<Model> snapshot = state_;
    if constexpr (std::same_as<Model, PoseContactModel>)
        snapshot.setFeatureIds(estimated_contact_positions_,estimated_landmarks_);
    return snapshot;
}

// Sets the robot's current state
template<ContactModel Model>
void BasicInEKF<Model>::setState(BasicRobotState<Model> state) {
    if constexpr (std::same_as<Model, PoseContactModel>) state.validateLayout();
    state_ = std::move(state);
    initializeStateMetadata();
}

// Return noise params
template<ContactModel Model>
BasicNoiseParams<Model> BasicInEKF<Model>::getNoiseParams() const { return noise_params_; }

// Return Kalman gain
template<ContactModel Model>
Eigen::MatrixXd BasicInEKF<Model>::getKalmanGain() const { return K_; }

// Return Adjoint matrix
template<ContactModel Model>
Eigen::MatrixXd BasicInEKF<Model>::getAdjoint_SEK3(const BasicRobotState<Model>& state) const { if constexpr (std::same_as<Model, PointContactModel>) return Adjoint_SEK3(state.getWorldX());
    else return state.groupAdjoint().topLeftCorner(state.dimP()-6,state.dimP()-6); }

// Return innovation
template<ContactModel Model>
Eigen::VectorXd BasicInEKF<Model>::getInnovation() const { return Z_; }

// Return residual
template<ContactModel Model>
Eigen::VectorXd BasicInEKF<Model>::getResidual() const { return Y_; }

// Sets the filter's noise parameters
template<ContactModel Model>
void BasicInEKF<Model>::setNoiseParams(BasicNoiseParams<Model> params) { noise_params_ = params; }

// Return filter's prior (static) landmarks
template<ContactModel Model>
mapIntVector3d BasicInEKF<Model>::getPriorLandmarks() const { return prior_landmarks_; }

// Set the filter's prior (static) landmarks
template<ContactModel Model>
void BasicInEKF<Model>::setPriorLandmarks(const mapIntVector3d& prior_landmarks) { prior_landmarks_ = prior_landmarks; }

// Return filter's estimated landmarks
template<ContactModel Model>
map<int,int> BasicInEKF<Model>::getEstimatedLandmarks() const { return estimated_landmarks_; }

// Return filter's estimated landmarks
template<ContactModel Model>
map<int,int> BasicInEKF<Model>::getEstimatedContactPositions() const { return estimated_contact_positions_; }

// Set the filter's contact state
template<ContactModel Model>
void BasicInEKF<Model>::setContacts(vector<pair<int,bool> > contacts) {
    // Insert new measured contact states
    for (vector<pair<int,bool> >::iterator it=contacts.begin(); it!=contacts.end(); ++it) {
        pair<map<int,bool>::iterator,bool> ret = contacts_.insert(*it);
        // If contact is already in the map, replace with new value
        if (ret.second==false) {
            ret.first->second = it->second;
        }
    }
    return;
}

// Return the filter's contact state
template<ContactModel Model>
std::map<int,bool> BasicInEKF<Model>::getContacts() const { return contacts_; }

// Set the true magnetic field
template<ContactModel Model>
void BasicInEKF<Model>::setMagneticField(Eigen::Vector3d& true_magnetic_field) { magnetic_field_ = true_magnetic_field; }

// Get the true magnetic field
template<ContactModel Model>
Eigen::Vector3d BasicInEKF<Model>::getMagneticField() const { return magnetic_field_; }

// Compute Analytical state transition matrix
template<ContactModel Model>
Eigen::MatrixXd BasicInEKF<Model>::StateTransitionMatrix(const Eigen::Vector3d& w, const Eigen::Vector3d& a,
                                           double dt, const Eigen::Matrix3d& G0,
                                           const Eigen::Matrix3d& G1, const Eigen::Matrix3d& G2) {
    Eigen::Vector3d phi = w*dt;
    Eigen::Matrix3d G0t = G0.transpose();
    Eigen::Matrix3d G1t = G1.transpose();
    Eigen::Matrix3d G2t = G2.transpose();
    
    int dimX = state_.dimX();
    int dimTheta = state_.dimTheta();
    int dimP = state_.dimP();
    Eigen::MatrixXd Phi = Eigen::MatrixXd::Identity(dimP,dimP);

    // Compute the complicated bias terms (derived for the left invariant case)
    Eigen::Matrix3d ax = skew(a);
    Eigen::Matrix3d wx = skew(w);
    const double dt2 = dt*dt;
    const double dt3 = dt2*dt;
    Eigen::Matrix3d Phi25L, Phi35L;
    if (phi.norm() < 0.5) {
        // Sum the gyro-bias coupling blocks of exp(A*dt) in the left error
        // coordinates. Recurrences use dimensionless -skew(w*dt), so accuracy
        // depends on angular increment rather than angular rate or sample rate.
        const Eigen::Matrix3d B = -wx*dt;
        Eigen::Matrix3d power = Eigen::Matrix3d::Identity();
        Eigen::Matrix3d velocity = ax;
        Eigen::Matrix3d position = Eigen::Matrix3d::Zero();
        Phi25L = 0.5*velocity;
        Phi35L.setZero();
        double inverse_factorial = 0.5;
        for (int n=3; n<=18; ++n) {
            position = (B*position + velocity).eval();
            power = (power*B).eval();
            velocity = (B*velocity + ax*power).eval();
            inverse_factorial /= n;
            Phi25L += inverse_factorial*velocity;
            Phi35L += inverse_factorial*position;
            if (inverse_factorial*inverse_factorial *
                (velocity.squaredNorm()+position.squaredNorm()) <= 1e-32*ax.squaredNorm()) break;
        }
        Phi25L *= dt2;
        Phi35L *= dt3;
    } else {
        Eigen::Matrix3d wx2 = wx*wx;
        double theta = w.norm();
        double theta2 = theta*theta;
        double theta3 = theta2*theta;
        double theta4 = theta3*theta;
        double theta5 = theta4*theta;
        double theta6 = theta5*theta;
        double theta7 = theta6*theta;
        double thetadt = theta*dt;
        double thetadt2 = thetadt*thetadt;
        double thetadt3 = thetadt2*thetadt;
        double sinthetadt = sin(thetadt);
        double costhetadt = cos(thetadt);
        double sin2thetadt = sin(2*thetadt);
        double cos2thetadt = cos(2*thetadt);
        double thetadtcosthetadt = thetadt*costhetadt;
        double thetadtsinthetadt = thetadt*sinthetadt;
        const Eigen::Matrix3d G3t = Gamma_SO3(-phi,3);
        Phi25L = G0t*(ax*G2t*dt2
        + ((sinthetadt-thetadtcosthetadt)/(theta3))*(wx*ax)
        - ((cos2thetadt-4*costhetadt+3)/(4*theta4))*(wx*ax*wx)
        + ((4*sinthetadt+sin2thetadt-4*thetadtcosthetadt-2*thetadt)/(4*theta5))*(wx*ax*wx2)
        + ((thetadt2-2*thetadtsinthetadt-2*costhetadt+2)/(2*theta4))*(wx2*ax)
        - ((6*thetadt-8*sinthetadt+sin2thetadt)/(4*theta5))*(wx2*ax*wx)
        + ((2*thetadt2-4*thetadtsinthetadt-cos2thetadt+1)/(4*theta6))*(wx2*ax*wx2) );

        Phi35L = G0t*(ax*G3t*dt3
        - ((thetadtsinthetadt+2*costhetadt-2)/(theta4))*(wx*ax)
        - ((6*thetadt-8*sinthetadt+sin2thetadt)/(8*theta5))*(wx*ax*wx)
        - ((2*thetadt2+8*thetadtsinthetadt+16*costhetadt+cos2thetadt-17)/(8*theta6))*(wx*ax*wx2)
        + ((thetadt3+6*thetadt-12*sinthetadt+6*thetadtcosthetadt)/(6*theta5))*(wx2*ax)
        - ((6*thetadt2+16*costhetadt-cos2thetadt-15)/(8*theta6))*(wx2*ax*wx)
        + ((4*thetadt3+6*thetadt-24*sinthetadt-3*sin2thetadt+24*thetadtcosthetadt)/(24*theta7))*(wx2*ax*wx2) );
    }

    // Fill out analytical state transition matrices
    if  ((state_.getStateType() == StateType::WorldCentric && error_type_ == ErrorType::LeftInvariant) || 
         (state_.getStateType() == StateType::BodyCentric && error_type_ == ErrorType::RightInvariant)) {
        // Compute left-invariant state transisition matrix
        Phi.block<3,3>(0,0) = G0t; // Phi_11
        Phi.block<3,3>(3,0) = -G0t*skew(G1*a)*dt; // Phi_21
        Phi.block<3,3>(6,0) = -G0t*skew(G2*a)*dt2; // Phi_31
        Phi.block<3,3>(3,3) = G0t; // Phi_22
        Phi.block<3,3>(6,3) = G0t*dt; // Phi_32
        Phi.block<3,3>(6,6) = G0t; // Phi_33
        for (int i=5; i<dimX; ++i) {
            Phi.block<3,3>(state_.covarianceIndex(i),state_.covarianceIndex(i)) = G0t; // Phi_(3+i)(3+i)
        }
        Phi.block<3,3>(0,dimP-dimTheta) = -G1t*dt; // Phi_15
        Phi.block<3,3>(3,dimP-dimTheta) = Phi25L; // Phi_25
        Phi.block<3,3>(6,dimP-dimTheta) = Phi35L; // Phi_35
        Phi.block<3,3>(3,dimP-dimTheta+3) = -G1t*dt; // Phi_26
        Phi.block<3,3>(6,dimP-dimTheta+3) = -G0t*G2*dt2; // Phi_36
    } else {
        // Compute right-invariant state transition matrix (Assumes unpropagated state)
        Eigen::Matrix3d gx = skew(g_);
        Eigen::Matrix3d R = state_.getRotation();
        Eigen::Vector3d v = state_.getVelocity();
        Eigen::Vector3d p = state_.getPosition();
        Eigen::Matrix3d RG0 = R*G0;
        Eigen::Matrix3d RG1dt = R*G1*dt;
        Eigen::Matrix3d RG2dt2 = R*G2*dt2;
        Phi.block<3,3>(3,0) = gx*dt; // Phi_21
        Phi.block<3,3>(6,0) = 0.5*gx*dt2; // Phi_31
        Phi.block<3,3>(6,3) = Eigen::Matrix3d::Identity()*dt; // Phi_32
        Phi.block<3,3>(0,dimP-dimTheta) = -RG1dt; // Phi_15
        Phi.block<3,3>(3,dimP-dimTheta) = -skew(v+RG1dt*a+g_*dt)*RG1dt + RG0*Phi25L; // Phi_25
        Phi.block<3,3>(6,dimP-dimTheta) = -skew(p+v*dt+RG2dt2*a+0.5*g_*dt2)*RG1dt + RG0*Phi35L; // Phi_35
        for (int i=5; i<dimX; ++i) {
            Phi.block<3,3>(state_.covarianceIndex(i),dimP-dimTheta) = -skew(state_.getVector(i))*RG1dt; // Phi_(3+i)5
        }
        Phi.block<3,3>(3,dimP-dimTheta+3) = -RG1dt; // Phi_26
        Phi.block<3,3>(6,dimP-dimTheta+3) = -RG2dt2; // Phi_36
    }
    return Phi;
}


// Compute Discrete noise matrix
template<ContactModel Model>
Eigen::MatrixXd BasicInEKF<Model>::DiscreteNoiseMatrix(Eigen::MatrixXd& Phi, double dt){
    if constexpr (std::same_as<Model, PointContactModel>) {
    int dimX = state_.dimX();
    int dimTheta = state_.dimTheta();
    int dimP = state_.dimP();    
    Eigen::MatrixXd G = Eigen::MatrixXd::Identity(dimP,dimP);

    // Compute G using Adjoint of Xk if needed, otherwise identity (Assumes unpropagated state)
    if  ((state_.getStateType() == StateType::WorldCentric && error_type_ == ErrorType::RightInvariant) || 
         (state_.getStateType() == StateType::BodyCentric && error_type_ == ErrorType::LeftInvariant)) {
        G.block(0,0,dimP-dimTheta,dimP-dimTheta) = Adjoint_SEK3(state_.getWorldX()); 
    }

    // Continuous noise covariance 
    Eigen::MatrixXd Qc = Eigen::MatrixXd::Zero(dimP,dimP); // Landmark noise terms will remain zero
    Qc.block<3,3>(0,0) = noise_params_.getGyroscopeCov(); 
    Qc.block<3,3>(3,3) = noise_params_.getAccelerometerCov();
    for(map<int,int>::iterator it=estimated_contact_positions_.begin(); it!=estimated_contact_positions_.end(); ++it) {
        // Contact random walk. Isotropic noise needs no frame rotation;
        // callers supplying anisotropic noise must use the IMU noise frame.
        Qc.block<3,3>(3+3*(it->second-3),3+3*(it->second-3)) = noise_params_.getContactCov();
    }
    Qc.block<3,3>(dimP-dimTheta,dimP-dimTheta) = noise_params_.getGyroscopeBiasCov();
    Qc.block<3,3>(dimP-dimTheta+3,dimP-dimTheta+3) = noise_params_.getAccelerometerBiasCov();

    // First-order discretization; truncation error depends on dt and dynamics.
    Eigen::MatrixXd PhiG = Phi * G;
    Eigen::MatrixXd Qd = PhiG * Qc * PhiG.transpose() * dt;
    return Qd;

    } else {

        const int n = state_.dimP(), bias = n-state_.dimTheta();
        Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(n,n);
        Q.block<3,3>(0,0) = noise_params_.getGyroscopeCov();
        Q.block<3,3>(3,3) = noise_params_.getAccelerometerCov();
        Q.block<3,3>(bias,bias) = noise_params_.getGyroscopeBiasCov();
        Q.block<3,3>(bias+3,bias+3) = noise_params_.getAccelerometerBiasCov();
        if (error_type_ == ErrorType::RightInvariant) {
            const Eigen::MatrixXd G = state_.groupAdjoint();
            Q = (G*Q*G.transpose()).eval();
        }
        for (const auto& [id,column] : estimated_contact_positions_) {
            Matrix6d G = Matrix6d::Zero();
            const Eigen::Matrix3d foot = state_.getFeatureRotation(column);
            if (error_type_ == ErrorType::RightInvariant) {
                G.topLeftCorner<3,3>() = foot;
                G.bottomRightCorner<3,3>() = foot;
            } else {
                G.topLeftCorner<3,3>() = state_.getRotation().transpose()*foot;
                G.bottomRightCorner<3,3>().setIdentity();
            }
            const int first = state_.covarianceIndex(column);
            Q.block<6,6>(first,first) += G*noise_params_.getContactCov()*G.transpose();
        }
        return Phi*Q*Phi.transpose()*dt;
    }
}


// InEKF Propagation - Inertial Data
template<ContactModel Model>
void BasicInEKF<Model>::Propagate(const Eigen::Matrix<double,6,1>& imu, double dt) {
    if constexpr (std::same_as<Model, PoseContactModel>) {
        if (!imu.allFinite() || !std::isfinite(dt) || dt<=0.0)
            throw std::invalid_argument("pose propagation requires finite IMU data and positive finite dt");
    }

    // Bias corrected IMU measurements
    Eigen::Vector3d w = imu.head(3)  - state_.getGyroscopeBias();    // Angular Velocity
    Eigen::Vector3d a = imu.tail(3) - state_.getAccelerometerBias(); // Linear Acceleration
    
    // Get current state estimate and dimensions
    Eigen::MatrixXd X = state_.getX();
    Eigen::MatrixXd P = state_.getP();
    int dimX = state_.dimX();
    int dimP = state_.dimP();
    int dimTheta = state_.dimTheta();

    //  ------------ Propagate Covariance --------------- //
    const Eigen::Vector3d phi = w*dt;
    const Eigen::Matrix3d G0 = Gamma_SO3(phi,0);
    const Eigen::Matrix3d G1 = Gamma_SO3(phi,1);
    const Eigen::Matrix3d G2 = Gamma_SO3(phi,2);
    Eigen::MatrixXd Phi = this->StateTransitionMatrix(w,a,dt,G0,G1,G2);
    Eigen::MatrixXd Qd = this->DiscreteNoiseMatrix(Phi, dt);
    Eigen::MatrixXd P_pred = Phi * P * Phi.transpose() + Qd;

    // If we don't want to estimate bias, remove correlation
    if (!estimate_bias_) {
        P_pred.block(0,dimP-dimTheta,dimP-dimTheta,dimTheta) = Eigen::MatrixXd::Zero(dimP-dimTheta,dimTheta);
        P_pred.block(dimP-dimTheta,0,dimTheta,dimP-dimTheta) = Eigen::MatrixXd::Zero(dimTheta,dimP-dimTheta);
        P_pred.block(dimP-dimTheta,dimP-dimTheta,dimTheta,dimTheta) = Eigen::MatrixXd::Identity(dimTheta,dimTheta);
    }    

    //  ------------ Propagate Mean --------------- // 
    Eigen::Matrix3d R = state_.getRotation();
    Eigen::Vector3d v = state_.getVelocity();
    Eigen::Vector3d p = state_.getPosition();

    Eigen::MatrixXd X_pred = X;
    if (state_.getStateType() == StateType::WorldCentric) {
        // Propagate world-centric state estimate
        X_pred.block<3,3>(0,0) = R * G0;
        X_pred.block<3,1>(0,3) = v + (R*G1*a + g_)*dt;
        X_pred.block<3,1>(0,4) = p + v*dt + (R*G2*a + 0.5*g_)*dt*dt;
    } else {
        // Propagate body-centric state estimate
        Eigen::MatrixXd X_pred = X;
        Eigen::Matrix3d G0t = G0.transpose();
        X_pred.block<3,3>(0,0) = G0t*R;
        X_pred.block<3,1>(0,3) = G0t*(v - (G1*a + R*g_)*dt);
        X_pred.block<3,1>(0,4) = G0t*(p + v*dt - (G2*a + 0.5*R*g_)*dt*dt);
        for (int i=5; i<dimX; ++i) {
            X_pred.block<3,1>(0,i) = G0t*X.block<3,1>(0,i);
        }
    } 

    //  ------------ Update State --------------- // 
    state_.setX(X_pred);
    state_.setP(P_pred);      
}


// Correct State: Right-Invariant Observation
template<ContactModel Model>
void BasicInEKF<Model>::CorrectRightInvariant(const Eigen::MatrixXd& Z, const Eigen::MatrixXd& H,
                                             const Eigen::MatrixXd& N, const Eigen::MatrixXd& state_noise_cross,
                                             bool covariance_is_right) {
    Eigen::MatrixXd P = state_.getP();
    if (error_type_==ErrorType::LeftInvariant && (std::same_as<Model, PointContactModel> || !covariance_is_right)) {
        const Eigen::MatrixXd transform = state_.groupAdjoint();
        P = (transform*P*transform.transpose()).eval();
    }
    Eigen::MatrixXd PHT = P*H.transpose();
    Eigen::MatrixXd S = H*PHT+N;
    const bool correlated = std::same_as<Model, PoseContactModel> && state_noise_cross.size()!=0;
    if (correlated) PHT += state_noise_cross;
    // Include both state/noise cross terms in the innovation covariance.
    if (correlated) {
        const Eigen::MatrixXd cross_innovation = H*state_noise_cross;
        S += cross_innovation+cross_innovation.transpose();
    }
    Eigen::LDLT<Eigen::MatrixXd> solver(S);
    if (solver.info()!=Eigen::Success || !solver.isPositive() ||
        (solver.vectorD().array()<=0.0).any() || !solver.vectorD().allFinite())
        throw std::runtime_error("InEKF: innovation covariance must be positive definite");
    const Eigen::MatrixXd K = solver.solve(PHT.transpose()).transpose();
    const Eigen::MatrixXd A = Eigen::MatrixXd::Identity(P.rows(),P.cols())-K*H;
    Eigen::MatrixXd posterior = A*P*A.transpose()+K*N*K.transpose();
    if (correlated) {
        const Eigen::MatrixXd cross_term = A*state_noise_cross*K.transpose();
        posterior -= cross_term+cross_term.transpose();
    }
    state_.retract(K*Z,true);
    if (error_type_==ErrorType::LeftInvariant) {
        const Eigen::MatrixXd transform = state_.groupAdjoint(true);
        posterior = (transform*posterior*transform.transpose()).eval();
    }
    state_.setP(posterior);
    K_ = K;
}

template<ContactModel Model>
void BasicInEKF<Model>::CorrectLeftInvariant(const Eigen::MatrixXd& Z, const Eigen::MatrixXd& H,
                                            const Eigen::MatrixXd& N) {
    Eigen::MatrixXd P = state_.getP();
    if (error_type_==ErrorType::RightInvariant) {
        const Eigen::MatrixXd transform = state_.groupAdjoint(true);
        P = (transform*P*transform.transpose()).eval();
    }
    const Eigen::MatrixXd PHT = P*H.transpose();
    const Eigen::MatrixXd S = H*PHT+N;
    Eigen::LDLT<Eigen::MatrixXd> solver(S);
    if (solver.info()!=Eigen::Success || !solver.isPositive() ||
        (solver.vectorD().array()<=0.0).any() || !solver.vectorD().allFinite())
        throw std::runtime_error("InEKF: innovation covariance must be positive definite");
    const Eigen::MatrixXd K = solver.solve(PHT.transpose()).transpose();
    const Eigen::MatrixXd A = Eigen::MatrixXd::Identity(P.rows(),P.cols())-K*H;
    Eigen::MatrixXd posterior = A*P*A.transpose()+K*N*K.transpose();
    state_.retract(K*Z,false);
    if (error_type_==ErrorType::RightInvariant) {
        const Eigen::MatrixXd transform = state_.groupAdjoint();
        posterior = (transform*posterior*transform.transpose()).eval();
    }
    state_.setP(posterior);
    K_ = K;
}

// Compute residual for kinematics measurement
template<ContactModel Model>
Eigen::VectorXd BasicInEKF<Model>::ComputeResidual(const vectorKinematics& measured_kinematics) requires std::same_as<Model, PointContactModel> {
    Eigen::VectorXd Y(3*measured_kinematics.size());
    int rows = 0;
    const Eigen::Matrix3d R = state_.getRotation();
    const Eigen::Vector3d p = state_.getPosition();
    vector<int> used_contact_ids;
    used_contact_ids.reserve(measured_kinematics.size());
    for (vectorKinematicsIterator it=measured_kinematics.begin(); it!=measured_kinematics.end(); ++it) {
        // Detect and skip if an ID is not unique (this would cause singularity issues in BasicInEKF<Model>::Correct)
        if (find(used_contact_ids.begin(), used_contact_ids.end(), it->id) != used_contact_ids.end()) { 
            cout << "Duplicate contact ID detected! Skipping measurement.\n";
            continue; 
        } else { used_contact_ids.push_back(it->id); }

        // Find contact indicator for the kinematics measurement
        map<int,bool>::iterator it_contact = contacts_.find(it->id);
        if (it_contact == contacts_.end()) { continue; } // Skip if contact state is unknown
        bool contact_indicated = it_contact->second;

        // See if we can find id estimated_contact_positions
        map<int,int>::iterator it_estimated = estimated_contact_positions_.find(it->id);
        bool found = it_estimated!=estimated_contact_positions_.end();

        // If contact is indicated and id is found in estimated_contacts_, then compute residual
        if (contact_indicated && found) {    
            // Fill out Y
            const int startIndex = rows;
            rows += 3;
            Eigen::Vector3d d = state_.getVector(it_estimated->second);  
            if (state_.getStateType() == StateType::WorldCentric) {
                Y.segment(startIndex,3) = R*it->pose.block<3,1>(0,3) - (d - p); 
            } else {
                Y.segment(startIndex,3) = R.transpose()*(it->pose.block<3,1>(0,3) - (p - d)); 
            }
        }
    }
    Y.conservativeResize(rows);
    return Y;
}

// Correct state using kinematics measured between imu and contact point.
// Thin wrapper that forwards to the correlated overload with no cross terms,
// so both entry points share a single implementation.
template<ContactModel Model>
void BasicInEKF<Model>::CorrectKinematics(const vectorKinematics& measured_kinematics) requires std::same_as<Model, PointContactModel> {
    this->CorrectKinematics(measured_kinematics, std::map<std::pair<int,int>, Eigen::Matrix3d>());
}

// Correct state using kinematics measured between imu and contact point, with
// optional within-foot cross-covariance blocks between contacts. With an empty
// cross_covariances map this reproduces the original block-diagonal behavior.
template<ContactModel Model>
void BasicInEKF<Model>::CorrectKinematics(const vectorKinematics& measured_kinematics,
                              const std::map<std::pair<int,int>, Eigen::Matrix3d>& cross_covariances) requires std::same_as<Model, PointContactModel> {
    vector<const Kinematics*> corrected, added;
    corrected.reserve(measured_kinematics.size());
    vector<pair<int,int>> removed;
    vector<int> used_ids;
    used_ids.reserve(measured_kinematics.size());
    for (const auto& measurement : measured_kinematics) {
        if (find(used_ids.begin(), used_ids.end(), measurement.id) != used_ids.end()) continue;
        used_ids.push_back(measurement.id);
        const auto contact = contacts_.find(measurement.id);
        if (contact == contacts_.end()) continue;
        const auto estimated = estimated_contact_positions_.find(measurement.id);
        if (!contact->second && estimated != estimated_contact_positions_.end()) {
            removed.push_back(*estimated);
        } else if (contact->second) {
            if (estimated == estimated_contact_positions_.end()) added.push_back(&measurement);
            else corrected.push_back(&measurement);
        }
    }

    auto cross = [&](int first, int second) -> Eigen::Matrix3d {
        const auto forward = cross_covariances.find({first, second});
        const auto reverse = cross_covariances.find({second, first});
        if (forward != cross_covariances.end()) {
            if (reverse != cross_covariances.end() &&
                !forward->second.isApprox(reverse->second.transpose(), 1e-12)) {
                throw std::invalid_argument("InEKF: conflicting contact cross covariances");
            }
            return forward->second;
        }
        if (reverse != cross_covariances.end()) return reverse->second.transpose();
        return Eigen::Matrix3d::Zero();
    };
    // Validate both key orientations before changing the filter state.
    if (!cross_covariances.empty()) {
        vector<int> active;
        for (const auto* m : corrected) active.push_back(m->id);
        for (const auto* m : added) active.push_back(m->id);
        for (size_t i=0; i<active.size(); ++i)
            for (size_t j=0; j<i; ++j) cross(active[i], active[j]);
    }

    const int dimP = state_.dimP();
    const int dimTheta = state_.dimTheta();
    const int rows = 3*corrected.size();
    const Eigen::Matrix3d old_rotation = state_.getWorldRotation();
    const Eigen::Matrix3d R = state_.getRotation();
    const Eigen::Vector3d p = state_.getPosition();
    const bool world = state_.getStateType() == StateType::WorldCentric;
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(rows,dimP);
    Eigen::MatrixXd N = Eigen::MatrixXd::Zero(rows,rows);
    Eigen::VectorXd Z(rows);
    for (size_t i=0; i<corrected.size(); ++i) {
        const auto& m = *corrected[i];
        const int column = estimated_contact_positions_.at(m.id);
        H.block<3,3>(3*i,6) = (world ? -1.0 : 1.0)*Eigen::Matrix3d::Identity();
        H.block<3,3>(3*i,3*column-dimTheta) = (world ? 1.0 : -1.0)*Eigen::Matrix3d::Identity();
        N.block<3,3>(3*i,3*i) = old_rotation*m.covariance.block<3,3>(3,3)*old_rotation.transpose();
        if (!cross_covariances.empty()) {
            for (size_t j=0; j<i; ++j) {
                N.block<3,3>(3*i,3*j) = old_rotation*cross(m.id,corrected[j]->id)*old_rotation.transpose();
                N.block<3,3>(3*j,3*i) = N.block<3,3>(3*i,3*j).transpose();
            }
        }
        const Eigen::Vector3d d = state_.getVector(column);
        if (world) Z.segment<3>(3*i) = R*m.pose.block<3,1>(0,3) - (d-p);
        else Z.segment<3>(3*i) = R.transpose()*(m.pose.block<3,1>(0,3) - (p-d));
    }

    // Retain the innovation system only when a new contact shares measurement
    // noise with a corrected one. Its conditional noise affects augmentation.
    bool mixed = false;
    if (!cross_covariances.empty()) {
        for (const auto& a : added)
            for (const auto& c : corrected)
                mixed = mixed || !cross(c->id,a->id).isZero(0.0);
    }
    Eigen::MatrixXd innovation_covariance;
    if (mixed) {
        Eigen::MatrixXd P = state_.getP();
        if ((world && error_type_ == ErrorType::LeftInvariant) ||
            (!world && error_type_ == ErrorType::RightInvariant)) {
            Eigen::MatrixXd transform = Eigen::MatrixXd::Identity(dimP,dimP);
            transform.topLeftCorner(dimP-dimTheta,dimP-dimTheta) =
                Adjoint_SEK3(world ? state_.getX() : state_.Xinv());
            P = (transform*P*transform.transpose()).eval();
        }
        innovation_covariance = H*P*H.transpose()+N;
    }
    Z_ = Z;
    if (rows > 0) {
        if (world) CorrectRightInvariant(Z,H,N);
        else CorrectLeftInvariant(Z,H,N);
    }
    Y_ = ComputeResidual(measured_kinematics);

    if (!added.empty()) {
        const int oldX = state_.dimX();
        const int group = dimP-dimTheta;
        const int new_rows = 3*added.size();
        const Eigen::Matrix3d new_rotation = state_.getWorldRotation();
        const bool aligned = (world && error_type_ == ErrorType::RightInvariant) ||
                             (!world && error_type_ == ErrorType::LeftInvariant);
        const bool transform_coordinates = mixed && !aligned;
        const bool world_noise = aligned || transform_coordinates;
        Eigen::MatrixXd F = Eigen::MatrixXd::Zero(new_rows,dimP);
        Eigen::MatrixXd new_noise = Eigen::MatrixXd::Zero(new_rows,new_rows);
        Eigen::MatrixXd shared = Eigen::MatrixXd::Zero(rows,new_rows);
        Eigen::MatrixXd X = Eigen::MatrixXd::Identity(oldX+added.size(),oldX+added.size());
        X.topLeftCorner(oldX,oldX) = state_.getX();
        for (size_t i=0; i<added.size(); ++i) {
            const auto& m = *added[i];
            F.block<3,3>(3*i,6).setIdentity();
            Eigen::Matrix3d G = Eigen::Matrix3d::Identity();
            if (world_noise) G = new_rotation;
            else F.block<3,3>(3*i,0) = skew(-m.pose.block<3,1>(0,3));
            new_noise.block<3,3>(3*i,3*i) = G*m.covariance.block<3,3>(3,3)*G.transpose();
            if (!cross_covariances.empty()) {
                for (size_t j=0; j<i; ++j) {
                    new_noise.block<3,3>(3*i,3*j) = G*cross(m.id,added[j]->id)*G.transpose();
                    new_noise.block<3,3>(3*j,3*i) = new_noise.block<3,3>(3*i,3*j).transpose();
                }
                if (mixed) {
                    for (size_t j=0; j<corrected.size(); ++j)
                        shared.block<3,3>(3*j,3*i) = old_rotation*cross(corrected[j]->id,m.id)*G.transpose();
                }
            }
            if (world) X.block<3,1>(0,oldX+i) = state_.getPosition()+state_.getRotation()*m.pose.block<3,1>(0,3);
            else X.block<3,1>(0,oldX+i) = state_.getPosition()-m.pose.block<3,1>(0,3);
        }
        Eigen::MatrixXd P = state_.getP();
        // Augment in the observation's invariant coordinates, then convert the
        // complete state back. This also accounts for a shifted contact mean.
        if (transform_coordinates) {
            Eigen::MatrixXd transform = Eigen::MatrixXd::Identity(dimP,dimP);
            transform.topLeftCorner(group,group) = Adjoint_SEK3(world ? state_.getX() : state_.Xinv());
            P = (transform*P*transform.transpose()).eval();
        }
        Eigen::MatrixXd old_new = P*F.transpose();
        Eigen::MatrixXd new_new = F*old_new+new_noise;
        if (mixed) {
            const Eigen::MatrixXd extra = K_*shared;
            old_new += extra;
            const Eigen::MatrixXd F_extra = F*extra;
            Eigen::LDLT<Eigen::MatrixXd> solver(innovation_covariance);
            new_new += F_extra+F_extra.transpose()-shared.transpose()*solver.solve(shared);
            const Eigen::VectorXd conditional_mean = shared.transpose()*solver.solve(Z);
            for (size_t i=0; i<added.size(); ++i) {
                const Eigen::Vector3d shift = conditional_mean.segment<3>(3*i);
                if (world) X.block<3,1>(0,oldX+i) -= shift;
                else X.block<3,1>(0,oldX+i) += state_.getRotation()*shift;
            }
        }
        // Insert all contact coordinates before the bias block, copying the old
        // covariance once instead of multiplying a full augmentation matrix.
        Eigen::MatrixXd augmented(dimP+new_rows,dimP+new_rows);
        augmented.topLeftCorner(group,group) = P.topLeftCorner(group,group);
        augmented.topRightCorner(group,dimTheta) = P.topRightCorner(group,dimTheta);
        augmented.bottomLeftCorner(dimTheta,group) = P.bottomLeftCorner(dimTheta,group);
        augmented.bottomRightCorner(dimTheta,dimTheta) = P.bottomRightCorner(dimTheta,dimTheta);
        augmented.block(0,group,group,new_rows) = old_new.topRows(group);
        augmented.block(group,0,new_rows,group) = old_new.topRows(group).transpose();
        augmented.block(group+new_rows,group,dimTheta,new_rows) = old_new.bottomRows(dimTheta);
        augmented.block(group,group+new_rows,new_rows,dimTheta) = old_new.bottomRows(dimTheta).transpose();
        augmented.block(group,group,new_rows,new_rows) = new_new;
        if (transform_coordinates) {
            Eigen::MatrixXd transform = Eigen::MatrixXd::Identity(augmented.rows(),augmented.cols());
            transform.topLeftCorner(group+new_rows,group+new_rows) =
                Adjoint_SEK3(world ? BasicRobotState<Model>(X).Xinv() : X);
            augmented = (transform*augmented*transform.transpose()).eval();
        }
        state_.setX(X);
        state_.setP(augmented);
        for (size_t i=0; i<added.size(); ++i) estimated_contact_positions_[added[i]->id] = oldX+i;
    }

    // Remove descending columns so remaining removal indices stay valid.
    sort(removed.begin(),removed.end(),[](const pair<int,int>& a, const pair<int,int>& b) { return a.second > b.second; });
    if (!removed.empty()) {
        Eigen::MatrixXd X = state_.getX(), P = state_.getP();
        for (const auto& contact : removed) {
            removeRowAndColumn(X,contact.second);
            removeRowAndColumn(P,3*contact.second-6,3);
            for (auto& landmark : estimated_landmarks_) if (landmark.second > contact.second) --landmark.second;
            for (auto& position : estimated_contact_positions_) if (position.second > contact.second) --position.second;
            estimated_contact_positions_.erase(contact.first);
        }
        state_.setX(X);
        state_.setP(P);
    }
}


// Create Observation from vector of landmark measurements
template<ContactModel Model>
void BasicInEKF<Model>::CorrectLandmarks(const vectorLandmarks& measured_landmarks) {
    Eigen::VectorXd Z, Y, b;
    Eigen::MatrixXd H, N, PI;

    vectorLandmarks new_landmarks;
    vector<int> used_landmark_ids;
    
    for (vectorLandmarksIterator it=measured_landmarks.begin(); it!=measured_landmarks.end(); ++it) {
        // Detect and skip if an ID is not unique (this would cause singularity issues in BasicInEKF<Model>::Correct)
        if (find(used_landmark_ids.begin(), used_landmark_ids.end(), it->id) != used_landmark_ids.end()) { 
            cout << "Duplicate landmark ID detected! Skipping measurement.\n";
            continue; 
        } else { used_landmark_ids.push_back(it->id); }

        // See if we can find id in prior_landmarks or estimated_landmarks
        mapIntVector3dIterator it_prior = prior_landmarks_.find(it->id);
        map<int,int>::iterator it_estimated = estimated_landmarks_.find(it->id);
        if (it_prior!=prior_landmarks_.end()) {
            // Found in prior landmark set
            int dimX = state_.dimX();
            int dimTheta = state_.dimTheta();
            int dimP = state_.dimP();
            int startIndex;

            // Fill out H
            startIndex = H.rows();
            H.conservativeResize(startIndex+3, dimP);
            H.block(startIndex,0,3,dimP) = Eigen::MatrixXd::Zero(3,dimP);
            if (state_.getStateType() == StateType::WorldCentric) {
                H.block(startIndex,0,3,3) = skew(it_prior->second); // skew(p_wl)
                H.block(startIndex,6,3,3) = -Eigen::Matrix3d::Identity(); // -I    
            } else {
                H.block(startIndex,0,3,3) = skew(-it_prior->second); // -skew(p_wl)
                H.block(startIndex,6,3,3) = Eigen::Matrix3d::Identity(); // I    
            }
            
            // Fill out N
            startIndex = N.rows();
            N.conservativeResize(startIndex+3, startIndex+3);
            N.block(startIndex,0,3,startIndex) = Eigen::MatrixXd::Zero(3,startIndex);
            N.block(0,startIndex,startIndex,3) = Eigen::MatrixXd::Zero(startIndex,3);
            N.block(startIndex,startIndex,3,3) = state_.getWorldRotation() * it->covariance * state_.getWorldRotation().transpose();
    
            // Fill out Z
            startIndex = Z.rows();
            Z.conservativeResize(startIndex+3, Eigen::NoChange);
            Eigen::Matrix3d R = state_.getRotation();
            Eigen::Vector3d p = state_.getPosition();
            const Eigen::Vector3d l = it_prior->second;
            if (state_.getStateType() == StateType::WorldCentric) {
                Z.segment(startIndex,3) = R*it->position - (l - p);
            } else {
                Z.segment(startIndex,3) = R.transpose()*(it->position - (p - it_prior->second)); 
            }            

        } else if (it_estimated!=estimated_landmarks_.end()) {;
            // Found in estimated landmark set
            int dimX = state_.dimX();
            int dimTheta = state_.dimTheta();
            int dimP = state_.dimP();
            int startIndex;

            // Fill out H
            startIndex = H.rows();
            H.conservativeResize(startIndex+3, dimP);
            H.block(startIndex,0,3,dimP) = Eigen::MatrixXd::Zero(3,dimP);
            if (state_.getStateType() == StateType::WorldCentric) {
                H.block(startIndex,6,3,3) = -Eigen::Matrix3d::Identity(); // -I
                H.block(startIndex,state_.covarianceIndex(it_estimated->second),3,3) = Eigen::Matrix3d::Identity(); // I
            } else {
                H.block(startIndex,6,3,3) = Eigen::Matrix3d::Identity(); // I
                H.block(startIndex,state_.covarianceIndex(it_estimated->second),3,3) = -Eigen::Matrix3d::Identity(); // -I
            }
            
            // Fill out N
            startIndex = N.rows();
            N.conservativeResize(startIndex+3, startIndex+3);
            N.block(startIndex,0,3,startIndex) = Eigen::MatrixXd::Zero(3,startIndex);
            N.block(0,startIndex,startIndex,3) = Eigen::MatrixXd::Zero(startIndex,3);
            N.block(startIndex,startIndex,3,3) = state_.getWorldRotation() * it->covariance * state_.getWorldRotation().transpose();
    
            // Fill out Z
            startIndex = Z.rows();
            Z.conservativeResize(startIndex+3, Eigen::NoChange);
            Eigen::Matrix3d R = state_.getRotation();
            Eigen::Vector3d p = state_.getPosition();
            Eigen::Vector3d l = state_.getVector(it_estimated->second);  
            if (state_.getStateType() == StateType::WorldCentric) {
                Z.segment(startIndex,3) = R*it->position - (l - p);
            } else {
                Z.segment(startIndex,3) = R.transpose()*(it->position - (p - l)); 
            }           

        } else {
            // First time landmark as been detected (add to list for later state augmentation)
            new_landmarks.push_back(*it);
        }
    }

    // Correct state using stacked observation
    if (Z.rows()>0) {
        if (state_.getStateType() == StateType::WorldCentric) {
            this->CorrectRightInvariant(Z,H,N);
        } else {
            this->CorrectLeftInvariant(Z,H,N);
        }
    }

    // Augment state with newly detected landmarks
    if (new_landmarks.size() > 0) {
        Eigen::MatrixXd X_aug = state_.getX(); 
        Eigen::MatrixXd P_aug = state_.getP();
        for (vectorLandmarksIterator it=new_landmarks.begin(); it!=new_landmarks.end(); ++it) {
            // Initialize new landmark mean
            int startIndex = X_aug.rows();
            X_aug.conservativeResize(startIndex+1, startIndex+1);
            X_aug.block(startIndex,0,1,startIndex) = Eigen::MatrixXd::Zero(1,startIndex);
            X_aug.block(0,startIndex,startIndex,1) = Eigen::MatrixXd::Zero(startIndex,1);
            X_aug(startIndex, startIndex) = 1;
            X_aug.block(0,startIndex,3,1) = state_.getPosition() + state_.getRotation()*it->position;

            // Initialize new landmark covariance via the augmentation map F.
            // TODO: Specialize the sparse augmentation map to avoid dense products.
            Eigen::MatrixXd F = Eigen::MatrixXd::Zero(state_.dimP()+3,state_.dimP());
            F.block(0,0,state_.dimP()-state_.dimTheta(),state_.dimP()-state_.dimTheta()) = Eigen::MatrixXd::Identity(state_.dimP()-state_.dimTheta(),state_.dimP()-state_.dimTheta()); // for old X
            F.block(state_.dimP()-state_.dimTheta()+3,state_.dimP()-state_.dimTheta(),state_.dimTheta(),state_.dimTheta()) = Eigen::MatrixXd::Identity(state_.dimTheta(),state_.dimTheta()); // for theta
            Eigen::MatrixXd G = Eigen::MatrixXd::Zero(F.rows(),3);
            // Blocks for new landmark
            if (error_type_==ErrorType::RightInvariant) {
                F.block(state_.dimP()-state_.dimTheta(),6,3,3) = Eigen::Matrix3d::Identity(); 
                G.block(G.rows()-state_.dimTheta()-3,0,3,3) = state_.getRotation();
            } else {
                F.block(state_.dimP()-state_.dimTheta(),6,3,3) = Eigen::Matrix3d::Identity(); 
                F.block(state_.dimP()-state_.dimTheta(),0,3,3) = skew(-it->position); 
                G.block(G.rows()-state_.dimTheta()-3,0,3,3) = Eigen::Matrix3d::Identity();
            }
            P_aug = (F*P_aug*F.transpose() + G*it->covariance*G.transpose()).eval();

            // Update state and covariance
            state_.setX(X_aug);
            state_.setP(P_aug);

            // Add to list of estimated landmarks
            estimated_landmarks_.insert(pair<int,int> (it->id, startIndex));
        }
    }
}


// Remove landmarks by IDs
template<ContactModel Model>
void BasicInEKF<Model>::RemoveLandmarks(const int landmark_id) {
     // Search for landmark in state
    map<int,int>::iterator it = estimated_landmarks_.find(landmark_id);
    if (it!=estimated_landmarks_.end()) {
        const int removed_column = it->second;
        // Get current X and P
        Eigen::MatrixXd X_rem = state_.getX(); 
        Eigen::MatrixXd P_rem = state_.getP();
        // Remove row and column from X
        removeRowAndColumn(X_rem, it->second);
        // Remove the landmark's 3x3 block from P.
        int startIndex = state_.covarianceIndex(it->second);
        removeRowAndColumn(P_rem, startIndex, 3);
        // Update all indices for estimated_landmarks and estimated_contact_positions
        for (map<int,int>::iterator it2=estimated_landmarks_.begin(); it2!=estimated_landmarks_.end(); ++it2) {
            if (it2->second > it->second)
                it2->second -= 1;
        }
        for (map<int,int>::iterator it2=estimated_contact_positions_.begin(); it2!=estimated_contact_positions_.end(); ++it2) {
            if (it2->second > it->second)
                it2->second -= 1;
        }
        // Remove from list of estimated landmark positions (after we are done with iterator)
        estimated_landmarks_.erase(it->first);
        // Update state and covariance
        state_.removeFeatureMetadata(removed_column);
        state_.setX(X_rem);
        state_.setP(P_rem);   
    }
}


// Remove landmarks by IDs
template<ContactModel Model>
void BasicInEKF<Model>::RemoveLandmarks(const std::vector<int> landmark_ids) {
    // Loop over landmark_ids and remove
    for (int i=0; i<landmark_ids.size(); ++i) {
        this->RemoveLandmarks(landmark_ids[i]);
    }
}


// Keep landmarks by IDs
template<ContactModel Model>
void BasicInEKF<Model>::KeepLandmarks(const std::vector<int> landmark_ids) {
    std::vector<int> removed;
    for (const auto& [id,column] : estimated_landmarks_)
        if (find(landmark_ids.begin(),landmark_ids.end(),id)==landmark_ids.end()) removed.push_back(id);
    for (int id : removed) RemoveLandmarks(id);
}

// Remove prior landmarks by IDs
template<ContactModel Model>
void BasicInEKF<Model>::RemovePriorLandmarks(const int landmark_id) {
    // Search for landmark in state
    mapIntVector3dIterator it = prior_landmarks_.find(landmark_id);
    if (it!=prior_landmarks_.end()) { 
        // Remove from list of estimated landmark positions
        prior_landmarks_.erase(it->first);
    }
}


// Remove prior landmarks by IDs
template<ContactModel Model>
void BasicInEKF<Model>::RemovePriorLandmarks(const std::vector<int> landmark_ids) {
    // Loop over landmark_ids and remove
    for (int i=0; i<landmark_ids.size(); ++i) {
        this->RemovePriorLandmarks(landmark_ids[i]);
    }
}


// Corrects state using magnetometer measurements (Right Invariant)
template<ContactModel Model>
void BasicInEKF<Model>::CorrectMagnetometer(const Eigen::Vector3d& measured_magnetic_field, const Eigen::Matrix3d& covariance) {
    // Eigen::VectorXd Y, b;
    // Eigen::MatrixXd H, N, PI;

    // // Get Rotation Estimate
    // Eigen::Matrix3d R = state_.getRotation();

    // // Fill out observation data
    // int dimX = state_.dimX();
    // int dimTheta = state_.dimTheta();
    // int dimP = state_.dimP();

    // // Fill out Y
    // Y.conservativeResize(dimX, Eigen::NoChange);
    // Y.segment(0,dimX) = Eigen::VectorXd::Zero(dimX);
    // Y.segment<3>(0) = measured_magnetic_field;

    // // Fill out b
    // b.conservativeResize(dimX, Eigen::NoChange);
    // b.segment(0,dimX) = Eigen::VectorXd::Zero(dimX);
    // b.segment<3>(0) = magnetic_field_;

    // // Fill out H
    // H.conservativeResize(3, dimP);
    // H.block(0,0,3,dimP) = Eigen::MatrixXd::Zero(3,dimP);
    // H.block<3,3>(0,0) = skew(magnetic_field_); 

    // // Fill out N
    // N.conservativeResize(3, 3);
    // N = R * covariance * R.transpose();

    // // Fill out PI      
    // PI.conservativeResize(3, dimX);
    // PI.block(0,0,3,dimX) = Eigen::MatrixXd::Zero(3,dimX);
    // PI.block(0,0,3,3) = Eigen::Matrix3d::Identity();
    

    // // Correct state using stacked observation
    // Observation obs(Y,b,H,N,PI);
    // if (!obs.empty()) {
    //     this->CorrectRightInvariant(obs);
    //     // cout << obs << endl;
    // }
}


// Observation of absolute position - GPS (Left-Invariant Measurement)
template<ContactModel Model>
void BasicInEKF<Model>::CorrectPosition(const Eigen::Vector3d& measured_position, const Eigen::Matrix3d& covariance, const Eigen::Vector3d& indices) {
    // Eigen::VectorXd Y, b;
    // Eigen::MatrixXd H, N, PI;

    // // Fill out observation data
    // int dimX = state_.dimX();
    // int dimTheta = state_.dimTheta();
    // int dimP = state_.dimP();

    // // Fill out Y
    // Y.conservativeResize(dimX, Eigen::NoChange);
    // Y.segment(0,dimX) = Eigen::VectorXd::Zero(dimX);
    // Y.segment<3>(0) = measured_position;
    // Y(4) = 1;       

    // // Fill out b
    // b.conservativeResize(dimX, Eigen::NoChange);
    // b.segment(0,dimX) = Eigen::VectorXd::Zero(dimX);
    // b(4) = 1;       

    // // Fill out H
    // H.conservativeResize(3, dimP);
    // H.block(0,0,3,dimP) = Eigen::MatrixXd::Zero(3,dimP);
    // H.block<3,3>(0,6) = Eigen::Matrix3d::Identity(); 

    // // Fill out N
    // N.conservativeResize(3, 3);
    // N = covariance;

    // // Fill out PI      
    // PI.conservativeResize(3, dimX);
    // PI.block(0,0,3,dimX) = Eigen::MatrixXd::Zero(3,dimX);
    // PI.block(0,0,3,3) = Eigen::Matrix3d::Identity();

    // // Modify measurement based on chosen indices
    // const double HIGH_UNCERTAINTY = 1e6;
    // Eigen::Vector3d p = state_.getPosition();
    // if (!indices(0)) { 
    //     Y(0) = p(0);
    //     N(0,0) = HIGH_UNCERTAINTY;
    //     N(0,1) = 0;
    //     N(0,2) = 0;
    //     N(1,0) = 0;
    //     N(2,0) = 0;
    //     } 
    // if (!indices(1)) { 
    //     Y(1) = p(1);
    //     N(1,0) = 0;
    //     N(1,1) = HIGH_UNCERTAINTY;
    //     N(1,2) = 0;
    //     N(0,1) = 0;
    //     N(2,1) = 0;
    //     } 
    // if (!indices(2)) { 
    //     Y(2) = p(2);
    //     N(2,0) = 0;
    //     N(2,1) = 0;
    //     N(2,2) = HIGH_UNCERTAINTY;
    //     N(0,2) = 0;
    //     N(1,2) = 0;
    //     } 

    // // Correct state using stacked observation
    // Observation obs(Y,b,H,N,PI);
    // if (!obs.empty()) {
    //     this->CorrectLeftInvariant(obs);
    //     // cout << obs << endl;
    // }
}


// Observation of absolute z-position of contact points (Left-Invariant Measurement)
template<ContactModel Model>
void BasicInEKF<Model>::CorrectContactPosition(const int id, const Eigen::Vector3d& measured_contact_position, const Eigen::Matrix3d& covariance, const Eigen::Vector3d& indices) {
    Eigen::VectorXd Z_full, Z;
    Eigen::MatrixXd PI, H_full, N_full, H, N;

    // See if we can find id estimated_contact_positions
    map<int,int>::iterator it_estimated = estimated_contact_positions_.find(id);
    if (it_estimated!=estimated_contact_positions_.end()) { 

        // Fill out PI
        int startIndex;
        for (int i=0; i<3; ++i) {
            if (indices(i) != 0) {
                startIndex = PI.rows();
                PI.conservativeResize(startIndex+1, 3);  
                PI.block(startIndex,0,1,3) = Eigen::MatrixXd::Zero(1,3);
                PI(startIndex,i) = 1;
            }  
        }
        if (PI.rows()==0) {
            return;
        }

        // Fill out observation data
        int dimX = state_.dimX();
        int dimTheta = state_.dimTheta();
        int dimP = state_.dimP();

        // Get contact position
        Eigen::Vector3d d = state_.getVector(it_estimated->second);

        // Fill out H
        H_full = Eigen::MatrixXd::Zero(3,dimP);
        H_full.block<3,3>(0,0) = -skew(d);
        H_full.block<3,3>(0,state_.covarianceIndex(it_estimated->second)) = Eigen::Matrix3d::Identity();
        H = PI*H_full;

        // Fill out N
        N_full = covariance;   
        N = PI*N_full*PI.transpose();

        // Fill out Z
        Z_full = measured_contact_position - d; 
        Z = PI*Z_full;

        // Correct
        this->CorrectRightInvariant(Z,H,N);
    }
}


template<ContactModel Model>
void BasicInEKF<Model>::CorrectContactPositionBatched(const std::vector<int>& ids, const Eigen::Vector3d& measured_contact_position, const Eigen::Matrix3d& covariance, const Eigen::Vector3d& indices) {
    // Build axis-selection matrix PI from indices
    Eigen::MatrixXd PI(0, 3);
    for (int i = 0; i < 3; ++i) {
        if (indices(i) != 0) {
            int r = PI.rows();
            PI.conservativeResize(r + 1, 3);
            PI.row(r).setZero();
            PI(r, i) = 1.0;
        }
    }
    if (PI.rows() == 0) return;
    const int k = PI.rows(); // axes constrained (1 for z-only)

    // Collect active contacts that exist in the state
    struct ActiveContact { int state_idx; Eigen::Vector3d d; };
    std::vector<ActiveContact> active;
    active.reserve(ids.size());
    for (int id : ids) {
        auto it = estimated_contact_positions_.find(id);
        if (it != estimated_contact_positions_.end()) {
            active.push_back({it->second, state_.getVector(it->second)});
        }
    }
    if (active.empty()) return;

    const int n      = static_cast<int>(active.size());
    const int dimP   = state_.dimP();
    const int dimTheta = state_.dimTheta();

    // Pre-compute per-contact block (same covariance for all)
    const Eigen::MatrixXd N_block = PI * covariance * PI.transpose(); // k×k

    // Stack H (k*n × dimP), N (k*n × k*n), Z (k*n)
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(k * n, dimP);
    Eigen::MatrixXd N = Eigen::MatrixXd::Zero(k * n, k * n);
    Eigen::VectorXd Z = Eigen::VectorXd::Zero(k * n);

    for (int j = 0; j < n; ++j) {
        const int    s = active[j].state_idx;
        const auto&  d = active[j].d;

        Eigen::MatrixXd H_full = Eigen::MatrixXd::Zero(3, dimP);
        H_full.block<3, 3>(0, 0)            = -skew(d);
        H_full.block<3, 3>(0, state_.covarianceIndex(s))   = Eigen::Matrix3d::Identity();

        H.block(k * j, 0, k, dimP)     = PI * H_full;
        N.block(k * j, k * j, k, k)    = N_block;
        Z.segment(k * j, k)             = PI * (measured_contact_position - d);
    }

    this->CorrectRightInvariant(Z, H, N);
}


void removeRowAndColumn(Eigen::MatrixXd& M, int index) {
    removeRowAndColumn(M, index, 1);
}

void removeRowAndColumn(Eigen::MatrixXd& M, int index, int count) {
    const int size = M.cols();
    const int remaining = size-index-count;
    M.block(index,0,remaining,size) = M.bottomRows(remaining).eval();
    M.block(0,index,size,remaining) = M.rightCols(remaining).eval();
    M.conservativeResize(size-count,size-count);
}

template<ContactModel Model>
void BasicInEKF<Model>::initializeStateMetadata() {
    if constexpr (std::same_as<Model, PoseContactModel>) {
        if (!g_.allFinite()) throw std::invalid_argument("gravity must be finite");
        state_.validateLayout();
        estimated_contact_positions_ = state_.contactIds();
        estimated_landmarks_ = state_.landmarkIds();
        contacts_.clear();
        for (const auto& [id,column] : estimated_contact_positions_) contacts_[id] = true;
    }
}

template class BasicInEKF<PointContactModel>;
template class BasicInEKF<PoseContactModel>;
} // end inekf namespace
