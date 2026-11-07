# Submission → variant → code → checkpoint

Paths are relative to `tree/` (our server root `/nvme4/tower-challenge-training`). "HF" = file in the Hugging Face
repository at the same relative path (see CHECKPOINTS.md). Identities can be recomputed with `tools/verify_package.py`.

## all10-rax-am-v6d-hk — submission `66f42b37-e962-4a24-b42f-947ab9fe5aeb`
model_revision `sha256:fd92a31a4c55c18e5112e46d54b0eca8c44133246977e40e2198f4c1cde05740`
dispatcher `rax_am_20261029/v6/all10am/all10am_dispatch.py --build v6d` (:9496), manifest `rax_am_20261029/v6/all10am/serve/rax-am-all10-v6d_manifest.json`

| Variants | Backend (port) | Shim | Bundle | Learned weights (HF) | Backend identity |
|---|---|---|---|---|---|
| T1-2, T1-3, T2-2, T2-3, T3-2, T3-3 | t123-v4 (:9711) | `rax_am_20261029/v3/shim/serve_am_t123.py` | `rax_am_20261029/v3/bundles/raxam-t123-v4` | `selector.npz`, `executor.npz` | `sha256:3868f63152f89768…` |
| T4-2, T4-3 | t4v6-4-2 (:9795), t4v6-4-3 (:9796) | `rax_am_20261029/v6/check/shim/serve_t4am.py` | `rax_am_20261029/v6/bundles/rax-am-t4-v7p-m` | `models/task4-{2,3}_*/selector.npz`, `executor.npz` | `sha256:a2f52c6d70228cea…` |
| T5-2 | t5v6-2 (:9756) | `rax_am_20261029/v5/shim/serve_raxam_t5.py` | `rax_am_20261029/v5/bundles/rax-am-t5-v2s.6` | `models/{exec,selcls,selrem}_task5-2_*.npz` | `sha256:78172a6566dce937…` |
| T5-3 | t5v9c-3 (:9791) | `rax_am_20261029/v6/check/shim/serve_raxam_t5.py` | `rax_am_20261029/v6/bundles/rax-am-t5-v2s.9c-h` | `models/{exec,selcls,selrem}_task5-3_*.npz` | `sha256:115c5786d6bdcc10…` |

## all10-rax-am-v6b-hk — submission `56e5dc08-330d-434c-99bb-6c5b5b17e56d`
model_revision `sha256:45f406d35af12e7acfe48df36de54ed090a7d0be730ca024a1b58ef70a9881a6`
dispatcher `rax_am_20261029/v6/all10am/all10am_dispatch.py --build v6b` (:9262), manifest `rax_am_20261029/v6/all10am/serve/rax-am-all10-v6b_manifest.json`

Identical to v6d except Task 4:

| Variants | Backend (port) | Shim | Bundle | Learned weights (HF) | Backend identity |
|---|---|---|---|---|---|
| T4-2, T4-3 | t4v2-4-2 (:9750), t4v2-4-3 (:9751) | `rax_am_20261029/v4/shim/serve_t4am.py` | `rax_am_20261029/v4/bundles/rax-am-t4-v2` | `models/task4-{2,3}_*/selector.npz`, `executor.npz` | `sha256:aa041df690a0a76f…` |

The two T5 bundles share the same learned weights (identical sha256); v2s.9c-h adds three classical modules for
Task 5-3 (`am_slow`, `am_slot`, `am_drop`), see the report.

## task123-pi05-MT3a2-final-mean8-camfix-interp30-v1-hk — submission `069db045-3eb0-4646-87bf-af11f9df7958`
model_revision `sha256:fd354e5c6a99947c0ca6e0bff340ded26dd67c721382f33dc8546df0739c1ceb`

| Variants | Server (port) | Checkpoint (HF) | Manifest |
|---|---|---|---|
| T1-2 … T3-3 (only T2-2 counts in our best) | `deployment/task_mt2_20261020/serve_mt3_30hz_v2.py` (:9268) | `comparison_mt/runs/pi05mt3a2_t123_events_offsets_s42_20261023/checkpoints/16800/params/` (orbax OCDBT, 18 files, 13.4 GB = 12.4 GiB; JAX, float32, 3.35 B parameters) | `deployment/task_mt2_20261020/serve/pi05-mt3a2i30_manifest.json` |

Normalisation (`norms_mt.npz`, `pi_normalization.npz`) and `config.json` are in the run directory in `tree/`.

## all10-rax-program-v1-hk — submission `fcea9688-e78d-4b09-bd0b-093ae206ec2c`
model_revision `sha256:5840bf2c92e90e0675f38bec523f2a860178f285616c0122dd7a3da21d9542ed`
dispatcher `monitor_20261028/allten/all10_dispatch.py` (:9495). No learned weights; every file is in `tree/`.

| Variants | Backend (port) | Shim | Bundle | Backend identity |
|---|---|---|---|---|
| T1-2 … T3-3 | rax-t123-v4 (:9482) | `rax_t123_20261027/shim/serve_program_t123.py` | `rax_t123_20261027/bundles/rax-t123-v4` | `sha256:7d408edbd6ccf7ab…` |
| T4-2 | rax-t4-v3 (:9462) | `rax_policy_20261024/shim/serve_program_t4.py` | `rax_policy_20261024/bundles/rax-t4-v3` | `sha256:40af4753755bbb3b…` |
| T4-3 | rax-t4-v4 (:9464) | same | `rax_policy_20261024/bundles/rax-t4-v4` | `sha256:2546a566c2ee5aa1…` |
| T5-2, T5-3 (only T5-3 counts) | rax-t5-v3 (:9470, :9471) | `rax_t5_20261026/shim/serve_program_t5.py` | `rax_t5_20261026/bundles/rax-t5-v3` | `sha256:debfda7ae343d632…` |
