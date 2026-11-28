#include "InEKF.h"
#include "PoseContact.h"

#include <set>
#include <stdexcept>

namespace inekf {
namespace {
void validateCovariance(const Eigen::MatrixXd& covariance) {
    if (!covariance.allFinite() || !covariance.isApprox(covariance.transpose(),1e-12))
        throw std::invalid_argument("pose measurement covariance must be finite and symmetric");
    if (covariance.rows()==0) return;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(covariance);
    if (solver.info()!=Eigen::Success || solver.eigenvalues().minCoeff() < -1e-12*covariance.norm())
        throw std::invalid_argument("joint pose measurement covariance must be positive semidefinite");
}

Matrix6d crossBlock(const std::map<std::pair<int,int>,Matrix6d>& cross, int a, int b) {
    const auto forward = cross.find({a,b}), reverse = cross.find({b,a});
    if (forward!=cross.end()) {
        if (reverse!=cross.end() && !forward->second.isApprox(reverse->second.transpose(),1e-12))
            throw std::invalid_argument("conflicting pose covariance pair orientations");
        return forward->second;
    }
    if (reverse!=cross.end()) return reverse->second.transpose();
    return Matrix6d::Zero();
}
}

template<ContactModel Model>
Eigen::VectorXd BasicInEKF<Model>::ComputeResidual(const vectorPoseKinematics& measurements) const
    requires std::same_as<Model, PoseContactModel> {
    Eigen::VectorXd residual(6*measurements.size());
    int rows=0;
    std::set<int> used;
    for (const auto& measurement : measurements) {
        if (!used.insert(measurement.id).second) throw std::invalid_argument("duplicate pose contact ID");
        const auto contact = estimated_contact_positions_.find(measurement.id);
        const auto active = contacts_.find(measurement.id);
        if (contact==estimated_contact_positions_.end() || active==contacts_.end() || !active->second) continue;
        residual.segment<6>(rows) = LinearizePoseContact(state_,contact->second,measurement.pose).innovation;
        rows += 6;
    }
    residual.conservativeResize(rows);
    return residual;
}

template<ContactModel Model>
std::map<int,Eigen::Matrix4d> BasicInEKF<Model>::getEstimatedContactPoses() const
    requires std::same_as<Model, PoseContactModel> {
    std::map<int,Eigen::Matrix4d> poses;
    for (const auto& [id,column] : estimated_contact_positions_) {
        Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
        T.topLeftCorner<3,3>() = state_.getFeatureRotation(column);
        T.topRightCorner<3,1>() = state_.getVector(column);
        poses[id] = T;
    }
    return poses;
}

template<ContactModel Model>
void BasicInEKF<Model>::CorrectKinematics(const vectorPoseKinematics& measurements,
                                        const std::map<std::pair<int,int>,Matrix6d>& cross)
    requires std::same_as<Model, PoseContactModel> {
    // Work on the complete joint distribution. Invalid input, a singular solve,
    // or a logarithm branch failure must not leave a partly augmented estimate.
    BasicInEKF candidate(*this);
    candidate.CorrectPoseBatch(measurements,cross);
    state_ = std::move(candidate.state_);
    estimated_contact_positions_ = std::move(candidate.estimated_contact_positions_);
    estimated_landmarks_ = std::move(candidate.estimated_landmarks_);
    K_ = std::move(candidate.K_);
    Z_ = std::move(candidate.Z_);
    Y_ = std::move(candidate.Y_);
}

template<ContactModel Model>
void BasicInEKF<Model>::CorrectPoseBatch(const vectorPoseKinematics& measurements,
                                      const std::map<std::pair<int,int>,Matrix6d>& cross)
    requires std::same_as<Model, PoseContactModel> {
    std::set<int> used;
    std::vector<const PoseKinematics*> active, corrected, added;
    std::map<int,int> raw_rows;
    for (const auto& measurement : measurements) {
        if (!used.insert(measurement.id).second) throw std::invalid_argument("duplicate pose contact ID");
        if (!IsSE3(measurement.pose)) throw std::invalid_argument("invalid FK pose");
        const auto flag = contacts_.find(measurement.id);
        if (flag==contacts_.end() || !flag->second) continue;
        raw_rows[measurement.id] = 6*active.size();
        active.push_back(&measurement);
        if (estimated_contact_positions_.count(measurement.id)) corrected.push_back(&measurement);
        else added.push_back(&measurement);
    }
    const int active_rows=6*active.size(), rows=6*corrected.size(), new_rows=6*added.size();
    Eigen::MatrixXd raw = Eigen::MatrixXd::Zero(active_rows,active_rows);
    for (size_t i=0; i<active.size(); ++i) {
        raw.block<6,6>(6*i,6*i) = active[i]->covariance;
        for (size_t j=0; j<i; ++j) {
            raw.block<6,6>(6*i,6*j) = crossBlock(cross,active[i]->id,active[j]->id);
            raw.block<6,6>(6*j,6*i) = raw.block<6,6>(6*i,6*j).transpose();
        }
    }
    validateCovariance(raw);
    const int n=state_.dimP(), group=n-6, oldX=state_.dimX(), augmented_n=n+new_rows;
    Eigen::MatrixXd P = state_.getP();
    if (error_type_==ErrorType::LeftInvariant && (rows || new_rows)) {
        const Eigen::MatrixXd transform = state_.groupAdjoint();
        P = (transform*P*transform.transpose()).eval();
    }
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(rows,augmented_n);
    Eigen::MatrixXd noise = Eigen::MatrixXd::Zero(rows,active_rows);
    Z_.resize(rows);
    for (size_t i=0; i<corrected.size(); ++i) {
        const auto& measurement = *corrected[i];
        const auto linearization = LinearizePoseContact(state_,estimated_contact_positions_.at(measurement.id),measurement.pose);
        Z_.segment<6>(6*i) = linearization.innovation;
        H.block(6*i,0,6,group) = linearization.state_jacobian.leftCols(group);
        H.block(6*i,group+new_rows,6,6) = linearization.state_jacobian.rightCols(6);
        noise.block<6,6>(6*i,raw_rows.at(measurement.id)) = linearization.noise_jacobian;
    }
    const Eigen::MatrixXd N = noise*raw*noise.transpose();
    Eigen::MatrixXd state_noise_cross;
    if (new_rows) {
        // True new-foot error is F*dx - B*n_new. Innovation noise is -Jlog*n_old.
        // Build the joint prior before correcting, so correlated touchdown is
        // conditioned once and every mean receives one group injection.
        Eigen::MatrixXd F = Eigen::MatrixXd::Zero(new_rows,n);
        Eigen::MatrixXd B = Eigen::MatrixXd::Zero(new_rows,active_rows);
        Eigen::Matrix4d base = Eigen::Matrix4d::Identity();
        base.topLeftCorner<3,3>() = state_.getRotation();
        base.topRightCorner<3,1>() = state_.getPosition();
        Eigen::MatrixXd X = Eigen::MatrixXd::Identity(oldX+added.size(),oldX+added.size());
        X.topLeftCorner(oldX,oldX) = state_.getX();
        for (size_t i=0; i<added.size(); ++i) {
            const Eigen::Matrix4d foot = base*added[i]->pose;
            const int column=oldX+i;
            X.block<3,1>(0,column) = foot.topRightCorner<3,1>();
            state_.setFeatureRotation(column,foot.topLeftCorner<3,3>());
            estimated_contact_positions_[added[i]->id] = column;
            F.block<3,3>(6*i,6).setIdentity();
            F.block<3,3>(6*i+3,0).setIdentity();
            const int raw_row=raw_rows.at(added[i]->id);
            B.block<3,3>(6*i,raw_row) = -foot.topLeftCorner<3,3>();
            B.block<3,3>(6*i+3,raw_row+3) = -foot.topLeftCorner<3,3>();
        }
        const Eigen::MatrixXd old_new = P*F.transpose();
        const Eigen::MatrixXd new_new = F*old_new+B*raw*B.transpose();
        Eigen::MatrixXd joint(augmented_n,augmented_n);
        joint.topLeftCorner(group,group) = P.topLeftCorner(group,group);
        joint.topRightCorner(group,6) = P.topRightCorner(group,6);
        joint.bottomLeftCorner(6,group) = P.bottomLeftCorner(6,group);
        joint.bottomRightCorner<6,6>() = P.bottomRightCorner<6,6>();
        joint.block(0,group,group,new_rows) = old_new.topRows(group);
        joint.block(group,0,new_rows,group) = old_new.topRows(group).transpose();
        joint.block(group+new_rows,group,6,new_rows) = old_new.bottomRows(6);
        joint.block(group,group+new_rows,new_rows,6) = old_new.bottomRows(6).transpose();
        joint.block(group,group,new_rows,new_rows) = new_new;
        state_.setX(X);
        state_.setP(joint);
        if (rows) {
            state_noise_cross = Eigen::MatrixXd::Zero(augmented_n,rows);
            state_noise_cross.middleRows(group,new_rows) = B*raw*noise.transpose();
        }
    } else if (rows) state_.setP(P);
    if (rows) CorrectRightInvariant(Z_,H,N,state_noise_cross,true);
    else {
        K_.resize(state_.dimP(),0);
        if (new_rows && error_type_==ErrorType::LeftInvariant) {
            const Eigen::MatrixXd transform = state_.groupAdjoint(true);
            const Eigen::MatrixXd joint = state_.getP();
            state_.setP(transform*joint*transform.transpose());
        }
    }
    vectorPoseKinematics corrected_measurements;
    for (const auto* measurement : corrected) corrected_measurements.push_back(*measurement);
    Y_ = ComputeResidual(corrected_measurements);

    // Contact flags are sufficient for liftoff; inactive FK data is unnecessary.
    std::vector<std::pair<int,int>> removed;
    for (const auto& [id,column] : estimated_contact_positions_)
        if (contacts_.count(id) && !contacts_.at(id)) removed.emplace_back(id,column);
    std::sort(removed.begin(),removed.end(),[](const auto& a,const auto& b) { return a.second>b.second; });
    for (const auto& [id,column] : removed) {
        const int first=state_.covarianceIndex(column), size=state_.dimP();
        const Eigen::MatrixXd oldP=state_.getP(), oldXmatrix=state_.getX();
        Eigen::MatrixXd retainedP(size-6,size-6), retainedX(oldXmatrix.rows()-1,oldXmatrix.cols()-1);
        for (int i=0; i<retainedP.rows(); ++i)
            for (int j=0; j<retainedP.cols(); ++j) retainedP(i,j)=oldP(i+(i>=first)*6,j+(j>=first)*6);
        for (int i=0; i<retainedX.rows(); ++i)
            for (int j=0; j<retainedX.cols(); ++j) retainedX(i,j)=oldXmatrix(i+(i>=column),j+(j>=column));
        state_.removeFeatureMetadata(column);
        state_.setX(retainedX);
        state_.setP(retainedP);
        estimated_contact_positions_.erase(id);
        for (auto& [other,other_column] : estimated_contact_positions_) if (other_column>column) --other_column;
        for (auto& [other,other_column] : estimated_landmarks_) if (other_column>column) --other_column;
    }
    state_.setFeatureIds(estimated_contact_positions_,estimated_landmarks_);
}

template Eigen::VectorXd BasicInEKF<PoseContactModel>::ComputeResidual(const vectorPoseKinematics&) const;
template std::map<int,Eigen::Matrix4d> BasicInEKF<PoseContactModel>::getEstimatedContactPoses() const;
template void BasicInEKF<PoseContactModel>::CorrectKinematics(const vectorPoseKinematics&,
    const std::map<std::pair<int,int>,Matrix6d>&);
template void BasicInEKF<PoseContactModel>::CorrectPoseBatch(const vectorPoseKinematics&,
    const std::map<std::pair<int,int>,Matrix6d>&);

}
