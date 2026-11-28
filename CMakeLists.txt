cmake_minimum_required(VERSION 3.16)
project(inekf LANGUAGES CXX)

if(DEFINED USE_CPP17)
    message(DEPRECATION "USE_CPP17 is retired; inekf now requires C++20")
endif()
option(USE_MUTEX "Use mutex in code" OFF)
option(INEKF_BUILD_TESTS "Build Catch2 unit tests (may fetch Catch2)" OFF)
option(INEKF_BUILD_EXAMPLES "Build examples and legacy timing programs" ON)
option(INEKF_BUILD_BENCHMARKS "Build the deterministic timing benchmark" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

add_library(inekf SHARED
    src/InEKF.cpp
    src/RobotState.cpp
    src/LieGroup.cpp
    src/SE3.cpp
    src/PoseContact.cpp
    src/PoseKinematics.cpp
    src/NoiseParams.cpp
    src/Observations.cpp
)
add_library(inekf::inekf ALIAS inekf)
target_include_directories(inekf PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(inekf PUBLIC Eigen3::Eigen)
target_compile_features(inekf PUBLIC cxx_std_20)
target_compile_definitions(inekf PUBLIC INEKF_USE_MUTEX=$<BOOL:${USE_MUTEX}>)

if(INEKF_BUILD_EXAMPLES)
    find_package(Boost 1.57 REQUIRED COMPONENTS system)
    foreach(example landmarks kinematics pose_contacts)
        add_executable(${example} src/examples/${example}.cpp)
        target_link_libraries(${example} PRIVATE inekf Boost::system)
    endforeach()
    foreach(benchmark propagation_speed correction_speed large_state_speed left_vs_right_error_dynamics)
        add_executable(${benchmark} src/tests/${benchmark}.cpp)
        target_link_libraries(${benchmark} PRIVATE inekf Boost::system)
    endforeach()
endif()

if(INEKF_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
if(INEKF_BUILD_BENCHMARKS)
    add_executable(inekf_benchmark tests/benchmark.cpp)
    target_link_libraries(inekf_benchmark PRIVATE inekf)
    add_executable(inekf_pose_benchmark tests/benchmark_pose.cpp)
    target_link_libraries(inekf_pose_benchmark PRIVATE inekf)
endif()

install(TARGETS inekf EXPORT inekfTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT inekfTargets NAMESPACE inekf:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/inekf)
configure_package_config_file(inekfConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/inekfConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/inekf
)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/inekfConfig.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/inekf)
export(EXPORT inekfTargets NAMESPACE inekf:: FILE ${CMAKE_CURRENT_BINARY_DIR}/inekfTargets.cmake)
