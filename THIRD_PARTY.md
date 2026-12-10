# License scope and attribution

The root MIT license applies to Team Sakai-authored code and documentation, including the new `src/rax_am` tools. It does not relicense third-party material or grant rights to separately hosted assets.

| Material | Source / treatment |
|---|---|
| `tree/comparison/vendor/openpi/` | Physical Intelligence openpi snapshot, commit `215abfb217dbac7d5f1273282331b9b1866c0479`; follow upstream notices and license. The portable RAX-AM path does not import it. |
| `tree/closed_loop_20261012/official/`, official track JSON, robot/calibration assets | TOWER-provided or derived benchmark assets; their original terms apply. Inclusion in the historical verification archive is not an MIT grant by this project. |
| TOWER-SimData | Separately obtained from `tower-benchmark/TOWER-SimData`; not redistributed by this release. Follow the dataset's terms and split protocol. |
| Hugging Face checkpoints | Separately hosted at `Sakai-model/tower-challenge-sakai-checkpoints`; consult the model repository's terms. Code licensing does not establish a new checkpoint license. |
| π0.5 base weights | Separate openpi assets; not downloaded by `rax-am fetch`. Follow their applicable terms. |
| `docs/media/` | Historical RAX-AM rollout recordings in the TOWER environment, attributed to Team Sakai/TOWER. These are demonstration assets, not training data or a blanket MIT license for benchmark visuals. |

Python dependencies are installed separately under their own licenses. Please retain upstream notices. If you discover an attribution omission, report the exact path in an issue so it can be corrected.
