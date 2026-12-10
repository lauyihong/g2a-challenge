# Portable release validation

This page records software checks for the new wrapper. Historical simulator results are in the technical report and are not re-measured by these checks.

The reproducible smoke command is `rax-am demo --task TASK --output runs/TASK-smoke.json`. It verifies frozen artifacts, evaluates actual networks on synthetic features and exercises the official protocol with blank-image hold observations and two resets per variant. It explicitly records `simulation: NOT_RUN`.

Validated on 2026-12-10:

| Check | Windows x64 / Python 3.12.16 | Ubuntu WSL x64 / Python 3.12.3 |
|---|---|---|
| Editable installation in isolated venv | PASS | PASS |
| Fixed public weight download and original backend hashes | PASS, all five backends | Same downloaded files verified |
| Exported networks: synthetic-feature forward | PASS, all five backends | PASS, all five backends |
| Protocol: all ten variants, two resets/inferences each | 20/20 PASS | 20/20 PASS |
| Unit/integration tests | 7 passed | 6 passed, 1 skipped (PyTorch not installed) |
| T4 trainer: 4 executor + 4 selector steps, export, NumPy reload | PASS on synthetic 64-row CPU fixture | Not run |

Machine-readable [smoke reports](validation/) include wrapper identity, evaluated backend identity, input audit, dependency versions and per-variant results. The T4 fixture deliberately contains unreadable validation/test sentinel files; training completes using only `train.npz`. It verifies software wiring, not learning on real demonstrations or model quality. T1–3/T5 training routes were checked with `--dry-run`, not full training.

The first pytest invocation encountered an inaccessible system temporary directory; final tests used an isolated temporary directory. A test fixture initially overlapped data/output paths and was corrected before the passing run. Neither issue changed frozen policies.

Dependencies used for inference: NumPy 2.5.5, SciPy 1.18.1, Pillow 12.3.0, msgpack 1.2.4, websockets 15.0.1. Windows training used PyTorch 2.15.0. These are recorded evidence, not a claim that every supported Python/OS combination has been tested. macOS and ARM have not been tested.

Complete raw-dataset training, a new Isaac Sim rollout, and a teacher-surpassing result are outside the evidence produced by these checks. The portable runtime has a new identity; unchanged historical bundles alone do not establish closed-loop equivalence of this wrapper.
