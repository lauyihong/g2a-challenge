# Training and export

The release invokes the original trainers and supplies portable module search paths. It does not include preprocessed training datasets. Obtain TOWER-SimData separately under its terms; use an explicit frozen train/validation split and never read the test split for training. Keep validation isolated from training and record source hashes before building arrays.

## T4: prepared arrays to NumPy weights

```bash
python -m pip install -e ".[train]"
rax-am train --task t4-2 --data data/t4/task4-2_full_tower_pushdown_2 --out runs/t4-2 -- --device cpu --steps 40000 --sel-steps 20000
```

Use `--device cuda:0` on a CUDA-capable PyTorch installation. Output must be new/empty and outside `tree/`. The wrapper writes `release_training.json` with trainer/input/output hashes and exit status. The original trainer writes `executor.npz`, `selector.npz` and `train_info.json`. These are new candidates: they do not inherit a released artifact identity or score.

`--data` contains `train.npz` with these arrays:

| Key | Shape / meaning |
|---|---|
| `cmd`, `qin` | `[N,16]`, target commands and measured joint/gripper inputs |
| `skill`, `k`, `progress` | `[N]`, skill, push index, progress |
| `offset` | `[N,3]`, training target pose offsets |
| `bound`, `next` | `[N]`, skill boundary and next-skill labels |
| `ep_end` | `[N]`, exclusive end of each trajectory in the flattened array |
| `sample` | `[N]` boolean, allowed sample starts |
| `aug` | `[N]`, 0 for demonstration, 1 for retargeted augmentation |

The data builder also emits `validation.npz`, `percept.json` and metadata. The trainer itself reads only `train.npz`; full validation/closed-loop evaluation is a separate step. Deploying retrained weights requires the matching perception constants and a new versioned bundle/manifest, not replacing files in the archived bundle.

Data/teacher sources (paths below are relative to `tree/`):

- `rax_am_20261029/t4/code/build_data.py`: constructs arrays from a guarded low-dimensional demonstration export; expects 44 training and 6 validation episodes per variant.
- `rax_am_20261029/t4/code/retarget_teacher.py`: geometric training-label retargeting.
- `rax_policy_20261024/bundles/rax-t4-v3/plan_t4.json` and `plan_<variant>.npz`: teacher reference geometry; the builder does not use command templates.
- `rax_am_20261029/v7/pulse/train/pulse_teacher.py`, `rules_m.json`: additional teacher processing for v6d's T4 v7p-m recipe. Base T4 training alone does not reproduce that recipe.

The archived builders still refer to server paths and a low-dimensional export not included in the verification package. A portable raw-HDF5 exporter and complete v6d data recipe remain follow-up work. Do not pass raw HDF5 to the trainer or claim that a tiny software fixture reproduces the official dataset/results.

## T1–3

```bash
rax-am train --task t123 --data data/t123 --out runs/t123 --dry-run -- --device cpu --epochs-exec 30 --epochs-sel 12
```

Remove `--dry-run` after preparing arrays. The trainer reads `train_<variant>.npz` for all six variants and any matching `train_*.json` provenance files. The builder also produces validation arrays; evaluate those separately. Contracts and construction are in `rax_am_20261029/t123/build/build_data.py`; training is in `t123/train/train_am.py`. The wrapper resolves `am_core` from the archived v3 inference bundle because the original `bundle_src` directory is not shipped.

## T5

```bash
rax-am train --task t5-2 --data data/t5 --out runs/t5-2 --dry-run -- --steps 60000
```

The original `rax_am_20261029/t5/tools/train_t5.py` requires CUDA and does not accept a CPU device flag. It expects `data_task5-2_tower_insertion_2_train.npz`, `data_task5-2_tower_insertion_2_validation.npz` and `data_task5-2_tower_insertion_2_meta.json` (use the 3 variant for `t5-3`). The wrapper resolves `am_common` from the selected inference bundle. `build_data_t5.py` documents the data construction but retains historical low-dimensional-data/teacher paths. Full T5 retraining has not been validated in the portable release.

## What to report

Report the data source and split hash, teacher version, privileged training labels, changed inputs/labels, hyperparameters, exported weight hashes, and held-out evaluation protocol. Simulation-generated data must be explicitly declared. Keep simulator dynamics, observations and success criteria fixed when comparing policies. See the technical report for the original recipes and limitations.
