#include "contact_comparison.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>

template<class Filter, class Initialize, class Correct>
void measure(const char* name,int iterations,Initialize initialize,Correct correct) {
    std::vector<double> times;
    double trace=0;
    for (int sample=0; sample<5; ++sample) {
        Filter filter;
        initialize(filter);
        for (int i=0; i<100; ++i) correct(filter);
        const auto start=std::chrono::steady_clock::now();
        for (int i=0; i<iterations; ++i) correct(filter);
        const auto stop=std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double,std::micro>(stop-start).count()/iterations);
        trace+=filter.getState().getP().trace();
    }
    std::sort(times.begin(),times.end());
    std::cout<<name<<','<<times[2]<<','<<times.front()<<','<<times.back()<<','<<trace<<'\n';
}

int main(int argc,char** argv) {
    const int iterations=argc>1 ? std::max(1,std::atoi(argv[1])) : 2000;
    const auto data=contact_comparison::inputs();
    std::cout<<"representation,median_us,min_us,max_us,checksum\n";
    measure<inekf::InEKF>("eight_correlated_corners",iterations,[](auto& f) {
        for (int id=0; id<8; ++id) f.setContacts({{id,true}});
    },[&](auto& f) { f.CorrectKinematics(data.points,data.point_cross); });
    measure<inekf::PoseInEKF>("two_joint_poses",iterations,[](auto& f) {
        f.setContacts({{0,true},{1,true}});
    },[&](auto& f) { f.CorrectKinematics(data.poses); });
}
