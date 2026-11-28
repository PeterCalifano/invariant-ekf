# Native pose-contact qualification, 2026-10-26

Release and a **fresh sanitizer build** pass all **66 cases / 1,896 assertions**.
The original 42 point cases remain enabled. There are no skipped tests or changed
numerical tolerances to accommodate the implementation. The added cases validate
mathematics independently: matrix exponentials/Frechet derivatives, high-order
finite differences, latent-Gaussian conditioning, continuous error dynamics,
world translation/yaw gauge and matched first-order corner/pose information.

Coverage includes simultaneous touchdown and mixed batches with multiple old/new
feet, interleaved input order, reversed nonsymmetric covariance keys, interleaved
landmarks, 6x6 sole-noise transport, exact marginalization, reacquisition,
snapshot restoration, large world origins and atomic invalid-input failures.

The fresh Debug sanitizer command was:

```sh
cmake -S . -B /tmp/inekf-pose-hgpi26sa/sanitized-final \
  -DINEKF_BUILD_TESTS=ON -DINEKF_BUILD_EXAMPLES=OFF \
  -DCMAKE_BUILD_TYPE=Debug \
  '-DCMAKE_CXX_FLAGS=-O1 -g1 -fsanitize=address,undefined -fno-omit-frame-pointer'
cmake --build /tmp/inekf-pose-hgpi26sa/sanitized-final -j2
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  /tmp/inekf-pose-hgpi26sa/sanitized-final/tests/inekf_tests --reporter compact
```

Earlier overlapping incremental sanitizer builds were discarded; the final
result comes from this new build directory and one build process. No sanitizer
suppressions were used. The Release transcript is the full discovered CTest suite.

Both aliases compile and run in build-tree and relocated installed consumers.
The consumer sets no language standard; `inekf::inekf` supplies C++20. Legacy
CMake variables were also checked. Default examples and legacy timing targets
build, and the self-contained pose example runs. The target remains Eigen-only
when examples/tests are disabled. New public aliases change binary symbols;
all consumers must rebuild.

## Timing

GCC 13.3 Release (-O3 -DNDEBUG), Eigen 3.4, Core i9-7960X, logical CPU 8.
Each run uses 100 warm-up calls and five samples. Point comparison uses three
paired before/after runs, 2,000 iterations (500 for 32 contacts), with the median
of the three per-run medians reported. Positive change means slower. Raw CSVs
are retained; point propagation differed by less than 0.6% in this run, and
correction/replacement did not regress. The baseline is the working tree saved
before the C++20/template extension, not a different upstream release.

| Correction representation | Median latency |
| --- | ---: |
| Eight correlated corners | 112.004 us |
| Two jointly estimated poses | 51.622 us |

Pose correction was **53.9% lower latency** for the fixture.
Its pose covariance equals the six-axis information from four correlated corner
observations at the nominal pose. An explicit synthetic 1 mm independent corner
noise models deformation directions in the fixture; it is not an automatic
library floor. Runtime includes pose validation and transaction handling. This
is a synthetic cost comparison, not a robot-accuracy or real-time guarantee.

See `point-comparison.csv`, `pose-vs-corners.csv`, test transcripts, compiler flags
and source hashes. Full source snapshots/builds used during implementation remain
under `/tmp/inekf-pose-hgpi26sa`; the durable evidence is in this directory.

The mathematical contract is in `../../pose-contact-math.md`. Only world-centric
pose states are qualified, with both existing invariant error choices. The model
assumes current FK noise is independent of the prior and previous calls. No
Hyper-2 integration, physical replay, body-centric pose support, temporal encoder
model, slip detector, or exact process-noise discretization is claimed.
