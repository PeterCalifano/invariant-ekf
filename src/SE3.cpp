#include "LieGroup.h"

#include <Eigen/Geometry>
#include <stdexcept>

namespace inekf {

bool IsSE3(const Eigen::Matrix4d& transform) {
    const Eigen::Matrix3d R = transform.topLeftCorner<3,3>();
    return transform.allFinite() &&
           (R.transpose()*R-Eigen::Matrix3d::Identity()).norm()<1e-9 &&
           std::abs(R.determinant()-1.0)<1e-9 &&
           (transform.row(3)-Eigen::RowVector4d(0,0,0,1)).norm()<1e-12;
}

Eigen::Matrix4d Inverse_SE3(const Eigen::Matrix4d& transform) {
    Eigen::Matrix4d result = Eigen::Matrix4d::Identity();
    result.topLeftCorner<3,3>() = transform.topLeftCorner<3,3>().transpose();
    result.topRightCorner<3,1>() = -result.topLeftCorner<3,3>()*transform.topRightCorner<3,1>();
    return result;
}

Eigen::Matrix4d Exp_SE3(const Vector6d& tangent) {
    Eigen::Matrix4d result = Eigen::Matrix4d::Identity();
    result.topLeftCorner<3,3>() = Exp_SO3(tangent.tail<3>());
    result.topRightCorner<3,1>() = LeftJacobian_SO3(tangent.tail<3>())*tangent.head<3>();
    return result;
}

namespace {
Eigen::Matrix3d inverseSO3Jacobian(const Eigen::Vector3d& phi, bool right) {
    const double angle2 = phi.squaredNorm();
    double coefficient;
    if (angle2<1e-4) {
        coefficient = 1.0/12.0+angle2*(1.0/720.0+angle2*(1.0/30240.0+angle2/1209600.0));
    } else {
        const double angle = std::sqrt(angle2);
        coefficient = (1.0-0.5*angle/std::tan(0.5*angle))/angle2;
    }
    const Eigen::Matrix3d W = skew(phi);
    return Eigen::Matrix3d::Identity()+(right ? 0.5 : -0.5)*W+coefficient*(W*W);
}

Matrix6d leftJacobian(const Vector6d& xi) {
    const Eigen::Matrix3d W = skew(xi.tail<3>()), U = skew(xi.head<3>());
    const double angle = xi.tail<3>().norm();
    if (angle<0.5) {
        // The upper-right block is linear in translation; convergence depends
        // on rotation. Eighteen terms bound truncation below roundoff here.
        Matrix6d ad = Matrix6d::Zero();
        ad.topLeftCorner<3,3>() = W;
        ad.topRightCorner<3,3>() = U;
        ad.bottomRightCorner<3,3>() = W;
        Matrix6d result = Matrix6d::Identity(), term = result;
        for (int n=1; n<=18; ++n) {
            term = (term*ad/(n+1.0)).eval();
            result += term;
        }
        return result;
    }
    const double a2 = angle*angle, a3=a2*angle, a4=a2*a2, a5=a4*angle;
    const double sn = std::sin(angle), cs = std::cos(angle);
    const Eigen::Matrix3d W2 = W*W;
    const Eigen::Matrix3d Q = 0.5*U
        + ((angle-sn)/a3)*(W*U+U*W+W*U*W)
        + ((a2+2.0*cs-2.0)/(2.0*a4))*(W2*U+U*W2-3.0*W*U*W)
        + ((2.0*angle-3.0*sn+angle*cs)/(2.0*a5))*(W*U*W2+W2*U*W);
    Matrix6d result = Matrix6d::Zero();
    result.topLeftCorner<3,3>() = LeftJacobian_SO3(xi.tail<3>());
    result.bottomRightCorner<3,3>() = result.topLeftCorner<3,3>();
    result.topRightCorner<3,3>() = Q;
    return result;
}
}

Vector6d Log_SE3(const Eigen::Matrix4d& transform) {
    if (!IsSE3(transform)) throw std::invalid_argument("invalid SE3 transform");
    Eigen::Quaterniond quaternion(transform.topLeftCorner<3,3>());
    quaternion.normalize();
    if (quaternion.w()<0.0) quaternion.coeffs() *= -1.0;
    const double sine_half = quaternion.vec().norm();
    const double angle = 2.0*std::atan2(sine_half,quaternion.w());
    if (std::acos(-1.0)-angle<=1e-7)
        throw std::invalid_argument("SE3 logarithm lies on the pi branch");
    Vector6d result;
    if (sine_half<1e-12) result.tail<3>() = 2.0*quaternion.vec();
    else result.tail<3>() = (angle/sine_half)*quaternion.vec();
    result.head<3>() = inverseSO3Jacobian(result.tail<3>(),false)*transform.topRightCorner<3,1>();
    return result;
}

Matrix6d Adjoint_SE3(const Eigen::Matrix4d& transform) {
    Matrix6d result = Matrix6d::Zero();
    result.topLeftCorner<3,3>() = transform.topLeftCorner<3,3>();
    result.bottomRightCorner<3,3>() = transform.topLeftCorner<3,3>();
    result.topRightCorner<3,3>() = skew(transform.topRightCorner<3,1>())*transform.topLeftCorner<3,3>();
    return result;
}

Matrix6d RightJacobian_SE3(const Vector6d& tangent) { return leftJacobian(-tangent); }

Matrix6d RightJacobianInverse_SE3(const Vector6d& tangent) {
    if (!tangent.allFinite() || tangent.tail<3>().norm()>=std::acos(-1.0)-1e-7)
        throw std::invalid_argument("SE3 log derivative is outside the principal branch");
    const Matrix6d jacobian = RightJacobian_SE3(tangent);
    const Eigen::Matrix3d inverse = inverseSO3Jacobian(tangent.tail<3>(),true);
    Matrix6d result = Matrix6d::Zero();
    result.topLeftCorner<3,3>() = inverse;
    result.bottomRightCorner<3,3>() = inverse;
    result.topRightCorner<3,3>() = -inverse*jacobian.topRightCorner<3,3>()*inverse;
    return result;
}

}
