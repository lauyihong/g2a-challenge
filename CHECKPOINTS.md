# Checkpoints

All learned weights are in the public Hugging Face model repository **`Sakai-model/tower-challenge-sakai-checkpoints`**
(https://huggingface.co/Sakai-model/tower-challenge-sakai-checkpoints, revision `dd3276f17e314fc9e2fc6d1c0360a65746ce09e4`). Files keep their original paths relative to our server
root, so downloading the repository into `tree/` completes the evaluated layout:

```bash
hf download Sakai-model/tower-challenge-sakai-checkpoints --repo-type model --revision dd3276f17e314fc9e2fc6d1c0360a65746ce09e4 --local-dir tree
python3 tools/verify_package.py --root tree        # recomputes all four official model_revision values
```

The sha256 of every file (Hugging Face and git) is in `tools/FILES_SHA256.tsv`; `SHA256SUMS.txt` in the Hugging Face
repository covers the weight files alone and can be checked with `sha256sum -c SHA256SUMS.txt` inside the download.

| Submission(s) | Variants | Checkpoint | Format | Size |
|---|---|---|---|---|
| v6b, v6d | T1-2 … T3-3 | `rax_am_20261029/v3/bundles/raxam-t123-v4/{selector,executor}.npz` | numpy npz (float32 MLP weights) | 12.8 MB |
| v6b | T4-2, T4-3 | `rax_am_20261029/v4/bundles/rax-am-t4-v2/models/task4-{2,3}_*/{selector,executor}.npz` | numpy npz | 32.2 MB |
| v6d | T4-2, T4-3 | `rax_am_20261029/v6/bundles/rax-am-t4-v7p-m/models/task4-{2,3}_*/{selector,executor}.npz` | numpy npz | 32.2 MB |
| v6b, v6d | T5-2 | `rax_am_20261029/v5/bundles/rax-am-t5-v2s.6/models/{exec,selcls,selrem}_task5-{2,3}_*.npz` (bundle holds both T5 variants; T5-2 uses the `task5-2` set) | numpy npz | 188 MB (both sets) |
| v6b, v6d | T5-3 | `rax_am_20261029/v6/bundles/rax-am-t5-v2s.9c-h/models/{exec,selcls,selrem}_task5-{2,3}_*.npz` (bundle holds both T5 variants; T5-3 uses the `task5-3` set) | numpy npz | 189 MB (both sets) |
| MT3a2 | T1-2 … T3-3 | `comparison_mt/runs/pi05mt3a2_t123_events_offsets_s42_20261023/checkpoints/16800/params/` | orbax OCDBT (JAX), 18 files | 13.4 GB (12.44 GiB) |
| RAX program | all | none (no learned weights; all files are in git) | — | — |

The T5 weights of v2s.6 and v2s.9c-h are byte-identical (the two bundles are both uploaded in full so that each bundle
directory is complete). Small non-weight model files (`stats.npz`, `percept.json`, `perc_ref_*.npz`, `card_*.json`,
`train_info.json`, MT3a2 `config.json` and normalisation files) are in git.
