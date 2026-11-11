# Clean-room reproduction check (2026-11-11)

Purpose: confirm that a reviewer starting from this repository and the public Hugging Face repository alone can
start the evaluated RAX-AM policies, in particular **Task 4-3** and **Task 5-2** (submission `66f42b37…`, all10-rax-am-v6d).

## Setup
- Fresh clone of this repository (commit `7b588e1`), fresh Python venv (WSL2 Ubuntu, CPU only) with only
  `numpy==2.4.6 msgpack==1.1.2 websockets==15.0.1 scipy==1.17.1 pillow==12.3.0`.
- RAX-AM weights downloaded **anonymously** from `Sakai-model/tower-challenge-sakai-checkpoints`,
  revision `dd3276f17e314fc9e2fc6d1c0360a65746ce09e4`, into `tree/` (π0.5 MT3a2 checkpoint not downloaded).
- `sudo ln -s "$PWD/tree" /nvme4/tower-challenge-training`, `ln -s <venv> tree/.venv` (README §3).

## Commands and results
```bash
grep rax_am SHA256SUMS.txt | sha256sum -c          # in tree/: all RAX-AM weight files OK
python3 tools/verify_package.py --root tree
LOG_DIR=/tmp/logs bash scripts/launch_rax_am.sh v6d
cd tree/rax_am_20261029/v6/all10am && ../../../.venv/bin/python probe_all10am.py ws://127.0.0.1:9496 v6d
```

| Check | Result |
|---|---|
| HF `SHA256SUMS.txt` (RAX-AM files) | OK |
| `verify_package.py` all10-rax-am-v6d (`66f42b37…`) | **PASS**, model_revision `sha256:fd92a31a…` reproduced |
| `verify_package.py` all10-rax-am-v6b (`56e5dc08…`) | **PASS** |
| `verify_package.py` all10-rax-program-v1 (`fcea9688…`) | **PASS** |
| `verify_package.py` π0.5 MT3a2 (`069db045…`) | not checked (13.4 GB checkpoint not downloaded); identity recomputed from the manifest matches |
| `launch_rax_am.sh v6d` | all 6 processes READY; T4-3 `:9796` `task4-3-rax-am-v3` `sha256:a2f52c6d…`, T5-2 `:9756` `task5-2-rax-am-v3` `sha256:78172a65…`; dispatcher `:9496` identity = official model_revision |
| `probe_all10am.py` (official-style check: identity + 2 resets + zero-image inference per variant) | **10/10 ALL_PASS**, T4-3 and T5-2 respond in ≈0.02 s |

Not covered here: a full Isaac Sim closed-loop rollout (needs a GPU host with the official simulator).

## Where the Task 4-3 / Task 5-2 implementation is
See [MAPPING.md](MAPPING.md). Task 4-3: shim `tree/rax_am_20261029/v6/check/shim/serve_t4am.py`, bundle
`tree/rax_am_20261029/v6/bundles/rax-am-t4-v7p-m`. Task 5-2: shim `tree/rax_am_20261029/v5/shim/serve_raxam_t5.py`,
bundle `tree/rax_am_20261029/v5/bundles/rax-am-t5-v2s.6`. The ACT / DP / π0.5 entry points on the old `main` branch
of this GitHub repository are unrelated to these weights.
