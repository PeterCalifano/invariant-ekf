#ifndef INEKF_CONTACT_MODELS_H
#define INEKF_CONTACT_MODELS_H

#include <concepts>
#include <Eigen/Dense>
#include <map>

namespace inekf {

struct PointContactModel { static constexpr int dimension = 3; };
struct PoseContactModel { static constexpr int dimension = 6; };

// Only the explicitly instantiated, mathematically defined models are admitted.
template<class Model>
concept ContactModel = std::same_as<Model, PointContactModel> ||
                       std::same_as<Model, PoseContactModel>;

using Vector6d = Eigen::Matrix<double, 6, 1>;
using Matrix6d = Eigen::Matrix<double, 6, 6>;

namespace detail {
struct EmptyContactStorage {};
struct PoseContactStorage {
    std::map<int, Eigen::Matrix3d> rotations; // X column -> world orientation
    std::map<int, int> contacts;             // snapshot ID -> X column
    std::map<int, int> landmarks;
};
}

}
#endif
