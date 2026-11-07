# Differences from the evaluated versions

**Files in the submission identities: none differ.** `tools/verify_package.py` recomputes all four official
`model_revision` values from the files in this repository plus the Hugging Face weights, and checks the sha256 of every
file listed in every frozen manifest. We ran it on our server against the live files and against this package (both
"ALL PASS"). The evaluated server processes were still running unchanged when the package was made (2026-11-05); none
was restarted between its official evaluation and packaging.

Things that are not covered by an identity hash but are included unchanged: the dispatcher code
(`all10am_dispatch.py`, `all10_dispatch.py`), `builds_v6.json`, the per-variant official track files (pinned by sha256 in
the launch commands), the MT3a2 launcher scripts, and the training code. Their sha256 are in `tools/FILES_SHA256.tsv`.

Differences and omissions:

1. **Launch wrappers.** MT3a2 was launched by `deployment/gpu4_rehost_20261024/run_mt3_gpu4.sh a2`, which runs the server
   through `gpu4_mt3_wrap.py`, a guard that pins physical GPU 4 of our machine and checks which other processes share it.
   Both files are included unchanged. `scripts/launch_mt3a2.sh` runs the same server with the same arguments and
   environment without that machine-specific guard. RAX-AM and RAX program scripts reproduce the systemd units exactly.
2. **Absolute paths.** The code uses `/nvme4/tower-challenge-training`; we kept the paths and ask reviewers to link
   `tree/` there instead of editing the code.
3. **Removed helper scripts** (4 files that only copied data between our own machines and contained server addresses):
   `rax_am_20261029/t5/tools/{bundle_to_autodl.sh, push.sh}`, `rax_am_20261029/v7/pulse/train/{copy_data_adl.sh, sync_bundle.sh}`.
4. **Not included:** logs, observation logs and evaluation outputs; the official TOWER-SimData dataset; preprocessed MT3a2
   training arrays (≈338 GB, rebuilt by `comparison_mt/prepare_mt.py` and `prepare_offsets_mt.py`); RAX-AM training
   arrays (rebuilt by the build scripts in Section 5 of the README); the pi0.5 base checkpoint
   (`gs://openpi-assets/checkpoints/pi05_base/params`); intermediate MT3 checkpoints (stage 1, stage 2, run A), which
   we can provide on request.
5. **Recorded GPU field.** The MT3a2 manifest's `gpu` field still shows the first start on GPU 0 (2026-10-23); the server
   was moved to GPU 4 on 2026-10-24 with the same identity. The field is not part of the identity.
6. **Track version string.** Our local copy of the Task 1–3 track file reports `20261010-v2-ood-30hz`; the official
   result reports `…-30hz-reconnect`. The local file only supplies the action bounds, variant list and dt to our server.
