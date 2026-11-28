# inekf
This repository contains a C++ library that implements an invariant extended Kalman filter (InEKF) for 3D aided inertial navigation. 

This filter can be used to estimate a robot's 3D pose and velocity using an IMU motion model for propagation. The following measurements are currently supported:
* Prior landmark position measurements (localization)
* Estiamted landmark position measurements (SLAM)
* Kinematic and contact measurements

The core theory was developed by Barrau and Bonnabel and is presented in:
["The Invariant Extended Kalman filter as a Stable Observer"](https://arxiv.org/abs/1410.1465).

Inclusion of kinematic and contact measurements is presented in:
["Contact-aided Invariant Extended Kalman Filtering for Legged Robot State Estimation"](https://arxiv.org/pdf/1805.10410.pdf).

A ROS wrapper for the filter is available at [https://github.com/RossHartley/invariant-ekf-ros](https://github.com/RossHartley/invariant-ekf-ros).

## Setup
### Requirements
* CMake 3.16 or later
* A C++20 compiler (the exported target propagates this requirement)
* [Eigen3 C++ Library](http://eigen.tuxfamily.org/index.php?title=Main_Page)

### Installation Using CMake
```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
cmake --install build --prefix /your/install/prefix
```

Examples and legacy timing programs build by default and require Boost.System.
For a library-only build, add `-DINEKF_BUILD_EXAMPLES=OFF`; only Eigen is required.
Build products stay in the build directory. CMake honors the chosen compiler,
build type, optimization flags, and install prefix.

Use the exported target from either the build tree (`inekf_DIR=.../build`) or an
installation (`CMAKE_PREFIX_PATH=.../prefix`):

```cmake
find_package(inekf CONFIG REQUIRED)
target_link_libraries(my_application PRIVATE inekf::inekf)
```

The legacy `inekf_INCLUDE_DIRS`, `inekf_LIBRARY_DIRS`, and `inekf_LIBRARIES`
variables remain available. Headers install directly under `include/`.

### Assertion tests and timing

Tests are opt-in. An installed Catch2 v3 is preferred; otherwise enabling tests
fetches v3.8.1. For offline builds, install Catch2 or supply a checkout using
`-DFETCHCONTENT_SOURCE_DIR_CATCH2=/path/to/Catch2`.

```sh
cmake -S . -B build -DINEKF_BUILD_TESTS=ON -DINEKF_BUILD_BENCHMARKS=ON
cmake --build build -j2
ctest --test-dir build --output-on-failure
./build/inekf_benchmark 2000
```

The benchmark reports median/minimum/maximum microseconds per operation over five
samples, after 100 warm-up calls. It covers 0, 2, 8, and 32 contacts. Optional
arguments select warm-up calls and samples, e.g. `inekf_benchmark 2 0 1` for a short
Callgrind run. Timing is diagnostic and is not a trajectory-accuracy test.

### Correlated contact measurements

`CorrectKinematics(measurements, cross_covariances)` accepts position-noise cross
blocks keyed by contact IDs. For example, corners reconstructed from common joint
encoders have `C_ij = J_i * Sigma_q * J_j.transpose()`. Supply self blocks in each
measurement's lower-right covariance block and cross blocks in the map. Express
all blocks in the IMU frame. A reverse pair is inferred by transposition;
conflicting entries for both orientations throw `std::invalid_argument`.

Correlations are retained during correction, joint contact initialization, and
mixed correction/initialization. Unknown or inactive IDs are ignored. An empty
map uses independent measurement noise. The complete measurement covariance must
be finite, symmetric, and positive semidefinite; measurements must be independent
of the prior state and earlier calls. Temporal correlation is outside this API.
The innovation must be positive definite. Rigidly related points may require a
physically justified independent noise floor; a failed innovation factorization
throws `std::runtime_error` before changing the estimate instead of propagating
an invalid matrix inverse. These checks do not validate every supplied covariance.

### Compile-time 6D pose contacts (C++20)

Choose the model through the C++ type; both specializations can coexist in one
program. Existing point-call source spelling remains available:

```cpp
inekf::InEKF points;  // BasicInEKF<PointContactModel>
inekf::PoseInEKF poses;  // BasicInEKF<PoseContactModel>
```

`PoseRobotState` and `PoseNoiseParams` are the corresponding pose-model types.
`CorrectKinematics` accepts `vectorPoseKinematics` for this specialization and
`vectorKinematics` for points; passing the wrong type is a compile-time error.
A concept constrains the supported model types. There is no runtime model
selector or virtual dispatch, and the point state has no pose-orientation storage.
Both specializations use the same navigation and correction implementation.
All consumers must rebuild: the aliases change binary symbols. `USE_CPP17` is
retired and C++11 mode is no longer supported.

A `PoseKinematics(id, T_IF, covariance)` measurement maps foot coordinates into
the navigation IMU frame. Its covariance is **right-local foot-frame noise**,
ordered **[translation; rotation]**, including all translation/rotation coupling.
This differs from the legacy point measurement's lower-right position block.
Supply optional 6x6 cross blocks under contact-ID pairs to retain shared FK noise.
Submit correlated current measurements together in one batch; their noise must be
independent of the prior and earlier calls. Cross-call encoder correlations are
outside this API.
The residual is `-Log(T_WF^-1 T_WI T_IF)` with an analytic SE(3) log derivative.
Foot position and orientation are jointly estimated with navigation, other feet,
and landmarks; touchdown does not create a fixed absolute world reference.

Two pose contacts produce a 27-coordinate joint covariance. Foot rotations have
separate SO(3) factors; they are not stored in the bias vector. `getState()`
returns the full pose state, including layout/ID metadata and covariance;
`getContactPose(id)` returns a world foot pose. Restore snapshots using the same
`ErrorType` as the originating filter, and restore external noise/gravity/prior-map
configuration separately. `setContacts` stages admission; a pose
correction removes false contacts even for an empty batch. Reacquisition starts
a new anchor. The supported pose state is world-centric, with either existing
invariant error choice.

Stance poses are static by default. `PoseNoiseParams::setContactNoise(Matrix6d)`
sets an optional sole-frame process covariance density, with translation units
m^2/s, rotation units rad^2/s and cross units m rad/s. It defaults to zero; it
is independent of the FK measurement covariance. The caller owns contact
admission, FK, IMU extrinsics and justified compliance/noise assumptions. No
velocity/no-slip update, stance-age inflation or automatic covariance floor is
added. Innovation covariance must be positive definite. The relative logarithm
branch within 1e-7 rad of pi is rejected without partially modifying the filter.

See [the mathematical derivation and contracts](doc/pose-contact-math.md), the
[implementation plan](doc/pose-contact-plan.md), and
[src/examples/pose_contacts.cpp](src/examples/pose_contacts.cpp). Build/run the
example with the default examples enabled:

```sh
./build/pose_contacts
./build/inekf_pose_benchmark 2000  # enable INEKF_BUILD_BENCHMARKS
```

The benchmark compares two pose contacts against eight correlated corners.
Its six-axis pose covariance matches the corner information at the nominal
linearization. Synthetic corner deformation noise is explicit in its fixture;
these inputs are not robot tuning or an accuracy qualification.

Native qualification: **66 cases / 1,896 assertions** pass in Release and a fresh
ASan/UBSan build. Independent algorithm references and all 42 prior point cases
remain enabled. With matched first-order measurement information, the synthetic
benchmark measured **51.6 us for two poses versus 112.0 us for eight correlated
corners**, including pose validation and transaction handling. Three paired point
runs showed no material regression. [Evidence and scope](doc/qualification-20261026/pose/README.md).

### Initial point-contact qualification (2026-10-26, before the pose extension)

The initial working tree added 28 Catch2 cases, a correction-only correlated
contact overload, documentation cleanup, and a row-removal wrapper. The tests and
correlated measurements are useful foundations. Correlation is optional for
existing independent-contact callers; it is needed to represent shared FK noise
when several points come from the same foot. The original overload silently
ignored correlations during contact initialization, so it was incomplete for
that application. The original removal wrapper still performed three removals
and did not optimize the work.

This pass completes correlated initialization and mixed correction/initialization,
preallocates contact observations and residuals, batches contact augmentation,
and compacts removed position coordinates in one operation. Kalman gains use an
LDLT solve with a positive-definiteness check and retain the Joseph covariance
update. Stable small-angle SO(3) integrals and transition series replace
cancellation-prone formulas, including the zero-rate integer-division defect.
Known-prior-landmark correction now uses the prior world position instead of
dereferencing a missing estimated landmark. No library class has virtual methods;
there was no virtual dispatch to remove.

All **42 cases / 1,585 assertions** pass in Release and with AddressSanitizer and
UndefinedBehaviorSanitizer. Nine cases fail against the initial working-tree
library. References include a continuous-system matrix exponential, an independent
dense Kalman update, and joint Gaussian conditioning. Coverage includes rotated
and nonsymmetric contact cross blocks, four shared-noise corners, both invariant
error coordinates on world-centric states, simultaneous initialization/correction,
known landmarks, singular innovations, and exact retained covariance on removal.
Default examples, a C++11 library-only build, build-tree consumers, relocated
installed consumers, and legacy CMake variables were checked. The library is
compiled once and linked into examples instead of recompiling it for each target.

The timing harness used the **default left-invariant mode**, GCC 13.3 Release
(`-O3 -DNDEBUG`), Eigen 3.4.0, and an Intel Core i9-7960X, pinned to logical CPU 8.
Each row is the median of five samples, with 100 warm-up calls; 2,000 iterations
were used for 0/2/8 contacts and 500 for 32. One replacement is a removal followed
by reinitialization of one contact. Selected results (microseconds per operation):

| Operation | Contacts | Before | After | Latency reduction |
| --- | ---: | ---: | ---: | ---: |
| Replace contact | 2 | 7.127 | 2.960 | 58.5% |
| Replace contact | 8 | 26.900 | 6.319 | 76.5% |
| Correct contacts | 8 | 118.396 | 110.573 | 6.6% |
| Correct contacts | 32 | 2982.311 | 2599.933 | 12.8% |

Propagation showed no consistent improvement at 2/8 contacts; its main change is
numerical correctness. The 32-contact timing is a scaling probe. CPU frequency,
allocator behavior, and host load affect timing; these are synthetic measurements,
not real-time guarantees. The short Callgrind workload (`2 0 1`, including setup)
used 229,669,344 instructions before and 54,316,550 after. A longer initial profile
attributed over 80% of instructions to dense matrix kernels. Hardware `perf` was
unavailable because tools for the running kernel were missing.

[Timing CSVs and test transcripts](doc/qualification-20261026/) preserve the initial
working-tree comparison. The benchmark and assertion cases are rerunnable from
source. Numerical changes intentionally alter covariance at small angular rates;
invalid innovation matrices now throw instead of passing through an inverse.
Public method signatures and the existing copy-returning getters remain available.
Tests are opt-in, install paths are relocatable, and build outputs stay outside
the source tree. These checks qualify native math and packaging; they do not
establish robot trajectory accuracy, downstream ROS integration, body-centric
operation, temporal-noise modeling, or an exact process-noise discretization.

## Examples
1. A landmark-aided inertial navigation example is provided at `src/examples/landmarks.cpp`
2. A contact-aided inertial navigation example is provided at `src/examples/kinematics.cpp`

## Citations
The contact-aided invariant extended Kalman filter is described in: 
* R. Hartley, M. G. Jadidi, J. Grizzle, and R. M. Eustice, “Contact-aided invariant extended kalman filtering for legged robot state estimation,” in Proceedings of Robotics: Science and Systems, Pittsburgh, Pennsylvania, June 2018.
```
@INPROCEEDINGS{Hartley-RSS-18, 
    AUTHOR    = {Ross Hartley AND Maani Ghaffari Jadidi AND Jessy Grizzle AND Ryan M Eustice}, 
    TITLE     = {Contact-Aided Invariant Extended Kalman Filtering for Legged Robot State Estimation}, 
    BOOKTITLE = {Proceedings of Robotics: Science and Systems}, 
    YEAR      = {2018}, 
    ADDRESS   = {Pittsburgh, Pennsylvania}, 
    MONTH     = {June}, 
    DOI       = {10.15607/RSS.2018.XIV.050} 
} 
```
The core theory of invariant extended Kalman filtering is presented in:
* Barrau, Axel, and Silvère Bonnabel. "The invariant extended Kalman filter as a stable observer." IEEE Transactions on Automatic Control 62.4 (2017): 1797-1812.
```
@article{barrau2017invariant,
  title={The invariant extended Kalman filter as a stable observer},
  author={Barrau, Axel and Bonnabel, Silv{\`e}re},
  journal={IEEE Transactions on Automatic Control},
  volume={62},
  number={4},
  pages={1797--1812},
  year={2017},
  publisher={IEEE}
}
```
