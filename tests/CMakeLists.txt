# ---------------------------------------------------------------------------
# Catch2 assertion test suite for the inekf library.
#
# Kept separate from the legacy timing benchmarks under src/tests/ (those are
# plain executables, not assertion tests, and are left untouched).
#
# Catch2 acquisition: prefer an installed Catch2 v3; otherwise fetch v3.8.1.
# For an offline / fast configure, point FetchContent at a local checkout:
#   -DFETCHCONTENT_SOURCE_DIR_CATCH2=/path/to/Catch2
# ---------------------------------------------------------------------------

find_package(Catch2 3 QUIET)
if (NOT Catch2_FOUND)
    message(STATUS "inekf tests: Catch2 v3 not found, fetching v3.8.1 via FetchContent")
    include(FetchContent)
    FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG        v3.8.1
    )
    FetchContent_MakeAvailable(Catch2)
    # Catch.cmake (catch_discover_tests) lives in the fetched source's extras/.
    list(APPEND CMAKE_MODULE_PATH "${catch2_SOURCE_DIR}/extras")
else()
    message(STATUS "inekf tests: using installed Catch2 ${Catch2_VERSION}")
endif()

add_executable(inekf_tests
    test_se3.cpp
    test_pose_math.cpp
    test_pose_lifecycle.cpp
    test_numerics.cpp
    test_contact_covariance.cpp
    test_lie_group.cpp
    test_robot_state.cpp
    test_propagation.cpp
    test_correct_kinematics.cpp
    test_correct_landmarks.cpp
)

# Link against the shipped library target (not a re-glob of sources) so the
# tests exercise the same translation units that get installed.
target_link_libraries(inekf_tests PRIVATE inekf Catch2::Catch2WithMain)
target_compile_features(inekf_tests PRIVATE cxx_std_14)

include(Catch)
catch_discover_tests(inekf_tests)
