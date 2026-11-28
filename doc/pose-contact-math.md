# Pose-contact mathematics and contracts

## State and error coordinates

The selected model is a C++20 type, not a runtime switch. `InEKF` aliases
`BasicInEKF<PointContactModel>`; `PoseInEKF` aliases the pose specialization of the
same filter. The point state has no pose-orientation storage. The implemented
pose state is world-centric and uses the product group
`SE_K(3) x SO(3)^m`: navigation rotation/velocity/position and all feature
positions form the first factor, and each stance-foot rotation has its own
SO(3) factor. IMU biases are additive. A foot's position is not duplicated in a
second pose container.

The joint covariance is ordered `[theta_I, v, p, features..., bg, ba]`.
A landmark/point feature contributes three coordinates; a pose feature contributes
`[d, phi_F]`, six coordinates. Features appear in X-column insertion order.
`covarianceIndex(column)` addresses P, whereas the column itself addresses X.
Rotations are not bias variables, and X alone does not determine dim(P).

Right-invariant errors satisfy `X_true = Exp(xi_R) X_hat` and
`Q_true = Exp(phi_R) Q_hat`. Left-invariant errors multiply on the right.
Consequently `xi_R = Ad_state xi_L`; the adjoint contains the usual SE_K(3)
blocks and a separate `Q_hat` block for each foot rotation. Bias blocks are
identity. Corrections inject the complete joint error once. All landmark and
absolute-contact-position corrections operate on the same P and update foot
orientations through their cross-covariances.

In particular, a pose feature's six-coordinate P block is **not** its raw
right-local SE(3) measurement covariance. In right-invariant state coordinates,
a world foot position perturbation is `delta_d_world = theta_I x d + delta_d`,
while its orientation perturbation is `phi_F x Q`. Frame/tangent conversion is
required when exporting another covariance convention. Snapshots preserve pose
rotations, IDs, feature layout, biases and full P; restore with the same
`ErrorType` as the originating filter.

## Measurement and differential

All transforms map coordinates from the second frame into the first. Z is
T_IF, the encoder FK pose in the navigation IMU frame:

    Z = T_IF_true Exp(n), n = [rho; phi] in the foot frame
    E = T_WF^-1 T_WI Z
    e = Log(E), z = -e

Submit all measurements sharing current FK noise together in one batch. Current
measurement noise is assumed independent of the prior state and previous calls;
cross-call encoder correlations are not inferred or stored.

Translation coordinates have units metres; rotation coordinates are rotation
vectors in radians. This is the Hyper-2 relative pose geometry, without its MRP
attitude scaling. The raw 6x6 covariance belongs to n, rather than to e. Cross
blocks Cov(n_i,n_j) use the respective two foot tangent frames; their reverse
pair is the transpose.

Let S = T_WI Z and J = J_r(Log(E))^-1. For right-invariant state errors,
`H = J Ad_(S^-1) D`, where the nonzero blocks of D are:

    D_translation,theta_I = skew(d)
    D_translation,p       = I
    D_translation,d       = -I
    D_translation,phi_F   = -skew(d)
    D_rotation,theta_I    = I
    D_rotation,phi_F      = -I

The implementation evaluates `Ad_(S^-1) D` using `d - S.translation()` first,
which avoids cancellation of large world-origin products. The measurement
noise Jacobian is **-J** because innovation is -e:

    z = H xi + V n, V = -J
    N_ij = V_i Cov(n_i,n_j) V_j^T

SE(3) exp uses the SO(3) left Jacobian for translation. Log uses its inverse.
The SE(3) right Jacobian uses the full translation/rotation coupling, with a
small-angle power series and a closed form outside that region. Its inverse
uses the corresponding triangular-block inverse. No finite differences run in
the filter. Exp/log and Jacobians are independently checked against matrix
exponentials, Frechet derivatives and high-order finite differences.

The logarithm/derivative excludes residual rotations within 1e-7 radians of pi.
An absolute FK rotation of pi is valid if the relative residual is away from
that branch. Active measurements must have a finite symmetric PSD joint noise
covariance. Innovation covariance must be positive definite. There is no
pseudoinverse fallback, eigenvalue clipping or automatically inserted noise.

## Touchdown and correlated conditioning

At touchdown the nominal foot is `T_WF_hat = T_WI_hat Z`. In right-invariant
coordinates its true error is

    xi_F = F xi_old + B n_new
    F_position,p = I; F_rotation,theta_I = I
    B = -diag(Q_F_hat, Q_F_hat)

Both minus signs matter. Raw FK error is part of the measured pose used to latch
the nominal anchor, so true-anchor error has the opposite sign. Simultaneous
feet share navigation uncertainty and may share FK noise. Assemble their entire
joint prior with these maps; do not initialize each foot independently.

When current old-foot and new-foot measurements share noise, the newly
augmented state is correlated with the old-foot innovation noise. With joint
prior Pa and C = Cov(xi_aug, v), build

    S = H Pa H^T + N + H C + C^T H^T
    K = (Pa H^T + C) solve(S)
    A = I - K H
    P+ = A Pa A^T + K N K^T - A C K^T - K C^T A^T

Here `v = V_old n_old`, so the new-foot rows of C are
`B Cov(n_new,n_old) V_old^T`. The old-state rows are zero. H has zero columns
for the new feet, so H C is zero for this model, but the shared correction
kernel retains the general expression.

This is the correlated Joseph covariance update. It is independently checked
by expressing state, new anchors and observations as linear maps of independent
latent Gaussian variables. If those maps are L and M and latent covariance is
Sigma, the reference posterior is `(L-K M) Sigma (L-K M)^T`. The implementation
does not use that reference construction. Mean injection occurs after this joint
conditioning, using one complete delta, including new foot rotations.
Touchdown is not applied a second time as an independent observation.

For left-invariant output, convert the full prior to right coordinates and the
full posterior back using the updated product-group adjoint. As in the existing
point IEKF, covariance uses the first-order invariant-error/Joseph convention;
it is not an exact covariance of a nonlinear group-valued posterior.

## Propagation and lifecycle

The nominal stance pose is stationary. Optional integrated sole-frame tangent
increments have covariance Q_F dt, with units m^2/s, rad^2/s and m rad/s for the
cross blocks. PoseNoiseParams defaults Q_F to zero. A configured Q_F is applied
independently to each foot; navigation, encoder and foot process noises are
assumed independent. The corresponding injection matrices are

    G_F,right = diag(Q_F_rotation, Q_F_rotation)
    G_F,left  = diag(R_I^T Q_F_rotation, I)

The full 6x6 density, including translation/rotation cross terms, is transported
before the existing first-order process-noise discretization. Pose rotation
error dynamics are zero for a stationary world foot. Position-factor dynamics
and all bias/feature correlations follow the shared navigation propagation.
Tests compare the transition against an independently assembled continuous
left-error-system matrix exponential, and test Q transport by differencing
otherwise identical noisy and noiseless propagations.

Liftoff removes all six coordinates and takes the exact marginal of retained
states. False contact flags are sufficient, including on an empty measurement
batch. Reacquisition constructs a new stance anchor. Validation and solves run
on a local transaction copy; input/branch/solve failures cannot partially modify
state, means, metadata or diagnostics. No history, replay owner, additional
persistent covariance, velocity constraint or slip detector is introduced.

## Validation boundaries

Tests cover nonidentity poses, both invariant coordinate choices, nonsymmetric
cross blocks, simultaneous and mixed touchdown, exact removal, landmark
cross-updates, snapshot restoration, invalid inputs, translation/yaw gauge
freedoms and world-gauge equivariance. The matched corner/pose test uses
information-equivalent covariance at a fixed tangent and a nonzero navigation
gain after IMU propagation. This establishes first-order equivalence at that
tangent, not equality of arbitrary nonlinear contact representations.

These are native mathematical and software contracts. No Hyper-2 integration,
robot replay, calibration qualification, body-centric pose filter, temporal
encoder-error model or global nonlinear convergence claim is included.
