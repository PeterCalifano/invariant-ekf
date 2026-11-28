#include "InEKF.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

namespace {
int warmup = 100;
int samples_count = 5;
inekf::vectorKinematics measurements(int count) {
    inekf::vectorKinematics result;
    for (int id = 0; id < count; ++id) {
        Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
        pose.block<3, 1>(0, 3) = Eigen::Vector3d(0.1 * (id % 4), 0.1 * (id / 4), -0.5);
        result.emplace_back(id, pose, 0.0025 * Eigen::Matrix<double, 6, 6>::Identity());
    }
    return result;
}

template<class Operation>
void measure(const std::string& name, int contacts, int iterations, Operation operation) {
    std::vector<double> samples;
    double checksum = 0.0;
    for (int sample = 0; sample < samples_count; ++sample) {
        inekf::InEKF filter;
        auto kin = measurements(contacts);
        std::vector<std::pair<int, bool>> flags;
        for (int id = 0; id < contacts; ++id) flags.emplace_back(id, true);
        filter.setContacts(flags);
        filter.CorrectKinematics(kin);
        for (int i = 0; i < warmup; ++i) operation(filter, kin);
        const auto start = Clock::now();
        for (int i = 0; i < iterations; ++i) operation(filter, kin);
        const auto stop = Clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(stop - start).count() / iterations);
        checksum += filter.getState().getP().trace();
    }
    std::sort(samples.begin(), samples.end());
    std::cout << name << ',' << contacts << ',' << iterations << ',' << samples[samples.size()/2]
              << ',' << samples.front() << ',' << samples.back() << ',' << checksum << '\n';
}
}

int main(int argc, char** argv) {
    const int iterations = argc > 1 ? std::max(1, std::atoi(argv[1])) : 2000;
    if (argc > 2) warmup = std::max(0, std::atoi(argv[2]));
    if (argc > 3) samples_count = std::max(1, std::atoi(argv[3]));
    std::cout << std::setprecision(9);
    std::cout << "operation,contacts,iterations,median_us,min_us,max_us,checksum\n";
    for (int contacts : {0, 2, 8, 32}) {
        const int count = contacts == 32 ? std::max(1, iterations / 4) : iterations;
        measure("propagate", contacts, count, [](inekf::InEKF& filter, const inekf::vectorKinematics&) {
            Eigen::Matrix<double, 6, 1> imu;
            imu << 0.2, -0.1, 0.3, 0.1, 0.2, 9.81;
            filter.Propagate(imu, 0.001);
        });
        if (contacts == 0) continue;
        measure("correct", contacts, count, [](inekf::InEKF& filter, const inekf::vectorKinematics& kin) {
            filter.CorrectKinematics(kin);
        });
        measure("replace_contact", contacts, count, [](inekf::InEKF& filter, const inekf::vectorKinematics& kin) {
            filter.setContacts({{0, false}});
            inekf::vectorKinematics first{kin.front()};
            filter.CorrectKinematics(first);
            filter.setContacts({{0, true}});
            filter.CorrectKinematics(first);
        });
    }
}
