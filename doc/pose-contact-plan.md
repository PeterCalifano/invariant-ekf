# Compile-time 6D pose contacts

## Agreed design

Extend the existing implementation with PointContactModel and PoseContactModel,
selected through a constrained BasicInEKF<Model> C++20 type. Preserve InEKF,
RobotState and NoiseParams as point aliases; add PoseInEKF, PoseRobotState and
PoseNoiseParams. Export both explicit specializations through inekf::inekf.
No runtime model selector, virtual dispatch, additional ROS/FK dependency,
Hyper-2 integration, commits or pushes. All downstream binaries require rebuilding.

Keep the navigation/position SE_K(3) subgroup and add one independent SO(3)
factor per pose contact. Pack covariance as [navigation rotation, velocity,
position, feature blocks in insertion order, gyro bias, accelerometer bias].
Point/landmark features use 3 coordinates; pose features use [position,rotation]
with 6 coordinates. Use explicit layout operations and one joint covariance.
Snapshot/restore includes pose means and feature metadata. Preserve point layout.

Pose measurements are T_IF, mapping foot to navigation IMU, with right-local
foot-frame covariance [translation,rotation]. Use e=Log(T_WF^-1 T_WI T_IF),
innovation=-e, exact logarithm derivatives and invariant-retraction Jacobians.
Retain full self and cross-contact covariances. Do not copy Hyper-2 MRP scaling.
Use LDLT/Joseph with the existing invariant covariance convention.

Initialize world foot poses from navigation and FK with all navigation/foot and
inter-foot cross-covariances. Condition joint augmentation correctly when current
measurements correlate old and new contacts; do not use touchdown twice. Remove
complete feature blocks at liftoff and rebuild fresh anchors at reacquisition.
Static pose means; optional 6x6 sole-frame process-noise density defaults to zero.
Support world-centric states and both invariant error types. Retain landmarks and
absolute contact-position updates. No temporal-noise, slip, velocity/no-slip model
or automatically invented noise floor. Validate inputs and reject the pi branch
within 1e-7 radians before mutation.

## Mathematical acceptance

Preserve all 42 point cases. Independently validate SE(3) exp/log/adjoint/log
Jacobians and state/noise/initialization Jacobians using finite differences.
Compare correction and conditional joint augmentation to independently constructed
dense Gaussian references, including nonidentity poses and nonsymmetric 6x6 cross
blocks. Test both invariant coordinates, global translation/yaw gauge, singular
innovations and atomic failure, simultaneous/mixed touchdown, exact marginalization,
landmark cross-updates, process-noise frame transport, and snapshot/reacquisition.
No disabled tests, weakened tolerances, or implementation-shaped references.

Build Release and ASan/UBSan; verify both installed/build-tree consumer types,
compile-time rejection of wrong measurements and existing examples. Repeat point
benchmarks and compare two poses versus eight corners with explicit covariance
assumptions. Save dated numerical and timing evidence, without robot accuracy claims.

## Execution

- Initial snapshot: saved outside the source tree before implementation
- Typed infrastructure: complete; C++20 aliases/concept and both exported specializations
- SE(3) math and independent tests: complete; matrix-exp/Frechet/finite-difference references
- Pose lifecycle and joint updates: complete; joint latent-Gaussian and gauge verification
- Qualification and final review: complete; 66 cases / 1,896 assertions in Release and fresh ASan/UBSan; native consumers/examples and three paired point benchmarks passed
- Evidence: qualification-20261026/pose/README.md; two-pose correction 51.622 us versus eight correlated corners 112.004 us on this host
- State: uncommitted; no Hyper-2 integration, staging, commits or pushes
