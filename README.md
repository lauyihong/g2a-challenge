# RAX-AM

**From demonstrations and a structured RAX teacher to learned skill selection and compact action models.**

[中文](README.zh-CN.md) · [Quick start](#quick-start) · [Training](docs/TRAINING.md) · [Technical report](report/TOWER_Sakai_technical_report.pdf) · [Contribute](CONTRIBUTING.md)

RAX-AM is Team Sakai's open research implementation for the TOWER bimanual manipulation challenge. It combines classical RGB perception with learned skill selectors and action executors. The released policies run on **CPU**, without a runtime LLM or an external API. We are opening the code, weights, training entry points and artifact checks so participants can reproduce, inspect and improve the approach.

This is an **early research release** based on the preserved `sakai-verification` submission archive. The portable command-line interface is new; historical evaluated artifacts remain in `tree/`.

## Watch the policy

| Tower transfer · RAX-AM v6d | Tower insertion · RAX-AM v6d |
|---|---|
| [![Tower transfer](docs/media/t13_raxam_v6d.jpg)](docs/media/t13_raxam_v6d.mp4) | [![Tower insertion](docs/media/t52_raxam_v6d.jpg)](docs/media/t52_raxam_v6d.mp4) |

Click a preview to open the recorded competition rollout. These are historical RAX-AM recordings; the quick-start smoke test below does not run a simulator.

## How it works

```mermaid
flowchart LR
    D[Training demonstrations] --> T[RAX structure and retargeting teacher]
    T --> L[Skill labels and action targets]
    L --> S[Learned skill selector]
    L --> E[Learned action executor]
    O[RGB images, instruction, joint state] --> P[Classical perception]
    P --> S
    S --> E
    E --> A[16-row action chunks at 30 Hz]
```

Training uses demonstration supervision, skill decomposition and geometric retargeting. Privileged demonstration state can be used to construct training labels; it is not a policy input at deployment. Delivered policies read official images, task/instruction and joint/gripper observations, plus their own command history. Exact input audits are in the backend manifests and `rax-am demo` output.

The current method still includes classical perception, task-specific structure and versioned action processing. It is not an end-to-end vision model. **Autonomous improvement beyond the RAX teacher is a research direction, not a demonstrated result of this release.**

## Results and scope

| Historical evaluation | Reported result | Meaning |
|---|---:|---|
| RAX-AM v6d, one all-ten submission | **91.93 score; 91/100 successful trials** | Single RAX-AM submission |
| Team best across variants and submissions | 93.58 | Includes RAX program and π0.5; not a single RAX-AM score |

See the [report](report/TOWER_Sakai_technical_report.pdf), [submission mapping](SUBMISSIONS.json) and [checkpoint mapping](MAPPING.md) for attribution. Portable release checks establish installation, artifact integrity and software behavior; they do not re-establish these historical simulator results.

## Quick start

Python 3.11+; CPU inference. Start with T1–3 (about **12.8 MB** of weights). Use an editable source installation: the CLI loads the preserved archive from this checkout.

```bash
git clone --branch codex/rax-am-first-release --single-branch https://github.com/lauyihong/g2a-challenge.git rax-am
cd rax-am
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -e .
rax-am fetch --task t123
rax-am demo --task t123 --output runs/t123-smoke.json
```

`fetch` downloads only the chosen bundle from a [fixed public Hugging Face revision](https://huggingface.co/Sakai-model/tower-challenge-sakai-checkpoints/tree/dd3276f17e314fc9e2fc6d1c0360a65746ce09e4), checks each file's size/SHA256 and verifies the archived backend identity. No account, GPU or dataset is required. Downloads are atomic and repeated runs reuse verified files. π0.5 weights are not included in this path.

`demo` runs the actual exported neural networks on synthetic features, then starts a temporary local WebSocket server and checks two reset/inference cycles per supported variant. Blank images exercise the safe hold path. **`software_status: PASS` is not manipulation success**; the report explicitly says `simulation: NOT_RUN`.

Other task selections: `t4-2`, `t4-3`, `t5-2`, `t5-3`. T4 downloads its shared two-variant bundle (~32 MB); each selected T5 archive bundle is ~377 MB because its identity covers both variants' networks. Run `fetch` before `demo` for each selection.

## Serve a policy

```bash
rax-am fetch --task t4-2
rax-am verify --task t4-2
rax-am serve --task t4-2 --port 8000
```

The server binds to `ws://127.0.0.1:8000` and speaks `tower-infer-v1` with `policy_id=rax-am-preview-t4-2`. Connect an evaluator using the matching official track and observations. Run one backend per process; `t123` covers six variants, other selections each expose one variant. The portable wrapper has its own identity and must not be submitted as the original evaluated revision. This release does not install Isaac Sim or provide a new simulator benchmark.

For the exact historical all-ten dispatcher, original launch commands and π0.5 comparison, use the [verification archive guide](HISTORICAL_VERIFICATION.md). Those scripts retain the original Linux paths and environment assumptions.

## Train and export

```bash
python -m pip install -e ".[train]"
rax-am train --task t4-2 --data data/t4/task4-2_full_tower_pushdown_2 --out runs/t4-2 --dry-run -- --device cpu
# After preparing the documented arrays, remove --dry-run to train and export .npz weights.
```

[Training guide](docs/TRAINING.md) describes the prepared-array contracts, teacher/data-build sources and task-specific commands. T4 supports CPU training; T5's archived trainer requires CUDA. The training wrapper records input/output hashes and invokes the preserved trainers. It does **not** turn raw TOWER HDF5 into a complete reproduction in one command: preprocessing portability and full retraining remain explicit follow-up work.

## Help shape the next version

We welcome reproducibility reports and focused experiments:

- Make the teacher-to-training-data pipeline portable, with frozen splits and data provenance.
- Compare smaller selectors/executors at matched closed-loop performance and CPU latency.
- Test whether correction data and improved labels can outperform the RAX teacher on a fixed held-out evaluation set.
- Ablate classical perception, skill boundaries, retargeting and action processing separately.

Open an [issue](https://github.com/lauyihong/g2a-challenge/issues) with your task, artifact revision, environment and evidence, or send a focused PR. See [contribution guidance](CONTRIBUTING.md), [research roadmap](docs/ROADMAP.md) and [release validation](docs/VALIDATION.md).

## Repository and licensing

| Path | Purpose |
|---|---|
| `src/rax_am/` | Portable install, selective weights, demo, service and training CLI |
| `tree/rax_am_20261029/` | Preserved RAX-AM inference bundles, teacher/data builders and trainers |
| `tree/rax_*` | Preserved structured RAX teacher/program implementations |
| `tools/`, `SUBMISSIONS.json` | Original SHA256 inventory and evaluated artifact identities |
| `report/`, `env/`, `scripts/` | Technical report and historical reproduction evidence |

Team-authored code is released under [MIT](LICENSE). Third-party code, official TOWER data/protocol assets and separately hosted weights retain their applicable terms; see [THIRD_PARTY.md](THIRD_PARTY.md). TOWER is the benchmark used here, not the name of this method or a dataset redistributed by this project.
