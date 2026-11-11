# TOWER Challenge — Team Sakai: code for the evaluated submissions

This repository contains the exact code, configuration and launch commands behind every submission that contributes to
our overall score, plus a script that recomputes the official `model_revision` of each submission from these files.
Learned weights are in the public Hugging Face repository listed in [CHECKPOINTS.md](CHECKPOINTS.md).
The technical report is `report/TOWER_Sakai_technical_report.pdf`.

## 1. Submissions and what they contain

| Submission ID | Model name | Policy | Variants that count in our per-variant best |
|---|---|---|---|
| `66f42b37-e962-4a24-b42f-947ab9fe5aeb` | all10-rax-am-v6d-hk | RAX-AM (learned skill selector + learned executor, classical perception) | T1-2, T1-3, T2-3, T3-2, T3-3, T4-3, T5-2 |
| `56e5dc08-330d-434c-99bb-6c5b5b17e56d` | all10-rax-am-v6b-hk | RAX-AM | T4-2 |
| `069db045-3eb0-4646-87bf-af11f9df7958` | task123-pi05-MT3a2-final-mean8-camfix-interp30-v1-hk | π0.5 multitask VLA, full fine-tune (Tasks 1–3) | T2-2 |
| `fcea9688-e78d-4b09-bd0b-093ae206ec2c` | all10-rax-program-v1-hk | RAX program: hand-designed closed-loop policy, no learned weights | T5-3 |

All four were evaluated on track `tower-sim-all` (30 Hz). The learned submissions alone (first three rows) already
cover all ten variants. With the RAX program counted (T5-3) the per-variant best is 93.58; we also propose the
alternative without it, 93.50 (T5-3 from v6d). See the report, Section 5 and Appendix A.

[SUBMISSIONS.json](SUBMISSIONS.json) maps every submission and variant to its backend process, port, manifest and
bundle. [MAPPING.md](MAPPING.md) gives the same mapping as a table, with the per-variant checkpoints.

## 2. Repository layout

```
tree/        files exactly as they were on our evaluation server, at their original paths relative to
             /nvme4/tower-challenge-training (the code uses these absolute paths)
env/         Python package lists, platform, systemd unit definitions of every evaluated process
scripts/     launch scripts that reproduce the systemd units
tools/       verify_package.py (identity check), FILES_SHA256.tsv (sha256 of every file in tree/ and on Hugging Face)
report/      technical report
```

Important paths inside `tree/`:

| What | Path |
|---|---|
| RAX-AM dispatcher (v6b and v6d) | `rax_am_20261029/v6/all10am/all10am_dispatch.py`, `builds_v6.json`, `serve/*_manifest.json` |
| RAX-AM backends (shims) | `rax_am_20261029/{v3,v4,v5,v6/check}/shim/` |
| RAX-AM inference bundles (code + learned weights) | `rax_am_20261029/{v3,v4,v5,v6}/bundles/` |
| RAX-AM training code | `rax_am_20261029/t123/{build,train}`, `t4/code`, `t5/tools`, `v7/pulse/train` |
| Protocol adapter shared by all servers | `closed_loop_20261012/tower_current_adapter.py`, `closed_loop_20261012/official/tower_protocol.py` |
| MT3a2 server | `deployment/task_mt2_20261020/serve_mt3_30hz_v2.py` (+ `serve_mt3_v2.py`, `serve_mt2_30hz.py`, `serve_mt2.py`) |
| MT3a2 training code | `comparison_mt/` (`train_mt_v2.py`, `train_mt_v2_mix.py`, `prepare_mt.py`, `prepare_offsets_mt.py`, `mt_phase.py`, `mt_prompt.py`), `evaluation/mt3_20261022/` |
| MT3a2 run configs, normalisation | `comparison_mt/runs/<run>/config.json`, `norms_mt.npz`, `pi_normalization.npz` |
| RAX program | `monitor_20261028/allten/` (dispatcher), `rax_t123_20261027/`, `rax_policy_20261024/`, `rax_t5_20261026/` |
| Official track files (pinned by sha256) | `deployment/task_mt_20261017/`, `rax_policy_20261024/ref/official/`, `deployment/task_t45_20261023/tracks/official/` |

## 3. Setup

Our evaluation server: Alibaba Cloud Linux 3 (kernel 5.10), Python 3.11.13, NVIDIA H20 (driver 580.105.08).
RAX-AM and the RAX program run on CPU only; MT3a2 needs one GPU (it used about 21 GB). `scripts/launch_mt3a2.sh`
sets `XLA_PYTHON_CLIENT_MEM_FRACTION=.22`, which is 21 GB of our 96 GB H20; on a smaller GPU start it with `MEM=0.9`.

```bash
git clone https://github.com/lauyihong/tower-challenge-sakai.git sakai && cd sakai
# 1. weights from Hugging Face, into the same tree
hf download Sakai-model/tower-challenge-sakai-checkpoints --repo-type model --revision dd3276f17e314fc9e2fc6d1c0360a65746ce09e4 --local-dir tree   # see CHECKPOINTS.md
# 2. check every file and recompute the official identities (standard library only)
python3 tools/verify_package.py --root tree                     # expect "ALL PASS"
# 3. the code uses absolute paths under /nvme4/tower-challenge-training
sudo mkdir -p /nvme4 && sudo ln -s "$PWD/tree" /nvme4/tower-challenge-training
```

**RAX-AM / RAX program venv** (`/nvme4/tower-challenge-training/.venv`). Inference imports only numpy, msgpack,
websockets and pillow; torch is used for training only. The full package list of the venv we used is
`env/requirements_rax_am_venv.txt`.

```bash
python3.11 -m venv tree/.venv
tree/.venv/bin/pip install numpy==2.4.6 msgpack==1.1.2 websockets==15.0.1 pillow==12.3.0   # inference
tree/.venv/bin/pip install -r env/requirements_rax_am_venv.txt                            # full (training)
```

**openpi venv for MT3a2** (`/nvme4/tower-challenge-training/comparison/vendor/openpi/.venv`). We used upstream openpi at
commit `215abfb217dbac7d5f1273282331b9b1866c0479` with no local modifications. `uv.lock`, `pyproject.toml` and
`src/openpi/models/pi0.py` from that commit are included in `tree/` (they are part of the model identity).

```bash
git clone https://github.com/Physical-Intelligence/openpi.git /tmp/openpi && git -C /tmp/openpi checkout 215abfb217dbac7d5f1273282331b9b1866c0479
cp -rn /tmp/openpi/. tree/comparison/vendor/openpi/          # -n keeps the included files; they are identical
cd tree/comparison/vendor/openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync && cd -
```

`env/packages_openpi_venv.txt` lists the installed versions (jax 0.5.3, flax 0.10.2, orbax-checkpoint 0.11.13).
MT3a2 also reads three official TOWER-SimData training episodes per task at start-up, to check the camera orientation;
put the dataset (`tower-benchmark/TOWER-SimData`) under `tree/data/data/<task>/`.

## 4. Inference

Every server speaks the official `tower-infer-v1` websocket protocol, listens on 127.0.0.1, emits 16 action rows per
request on the 30 Hz track, and checks the sha256 of its track file at start-up.

```bash
scripts/launch_rax_am.sh v6d       # all10-rax-am-v6d: 5 backends + dispatcher on :9496
scripts/launch_rax_am.sh v6b       # all10-rax-am-v6b: same, T4 backends differ; dispatcher on :9262
scripts/launch_rax_program.sh      # all10-rax-program-v1: 5 backends + dispatcher on :9495
scripts/launch_mt3a2.sh            # MT3a2 on :9268 (GPU)
```

The scripts reproduce the systemd units in `env/systemd/` (same interpreter, arguments, working directories and
environment). Each backend freezes a manifest of the sha256 of all its files and refuses to start when they change; each
dispatcher refuses to start unless every backend reports the identity it expects. Seeds: the RAX-AM and RAX program
servers are deterministic; MT3a2 derives its sampling noise from the episode seed sent by the evaluator.

During the official evaluation the public endpoint was a path-checking gateway plus a TLS relay that forwarded the
websocket traffic unchanged to these local ports; it is not part of the policy and is not included.

## 5. Training

See the report (Section 3) for the full description. Entry points:

| Model | Data build | Training |
|---|---|---|
| RAX-AM T1–3 | `rax_am_20261029/t123/build/build_data.py` | `rax_am_20261029/t123/train/train_am.py` (args in the bundle `manifest.json`) |
| RAX-AM T4 v2 (v6b) | `rax_am_20261029/t4/code/build_data.py`, `retarget_teacher.py` | `rax_am_20261029/t4/code/train_t4am.py` (args in `models/*/train_info.json`) |
| RAX-AM T4 v7p-m (v6d) | `rax_am_20261029/v7/pulse/train/pulse_teacher.py` with `rules_m.json`, then the T4 build | same trainer (`train_info.json`) |
| RAX-AM T5 | `rax_am_20261029/t5/tools/build_data_t5.py` | `rax_am_20261029/t5/tools/train_t5.py` (args in `models/card_*.json`) |
| MT3a2 | `comparison_mt/prepare_mt.py`, `prepare_offsets_mt.py` | `comparison_mt/train_mt_v2.py` (stages 1–2), `train_mt_v2_mix.py` (runs A, A+); launcher `evaluation/mt3_20261022/launch_mt3_v3.sh a2`; full config in `comparison_mt/runs/*/config.json` |

All training data come from the official TOWER-SimData demonstrations (train split only). No data generated by running a
policy in simulation were used for the submitted models.

## 6. Differences from the evaluated versions

See [DIFFERENCES.md](DIFFERENCES.md). In short: no file that is part of a submission identity differs. We removed four
helper scripts that only copied files between our own machines (they contained server addresses), and we do not
include log files, evaluation outputs, the 338 GB of preprocessed MT3a2 training arrays (rebuilt by the preparation
scripts from the official HDF5 files), or the pi0.5 base checkpoint (`gs://openpi-assets/checkpoints/pi05_base`).
