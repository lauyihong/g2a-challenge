# Contributing to RAX-AM

Start with the README quick start and include `rax-am demo --output ...` results in a reproducibility issue. Report the commit, Python/OS, task and weight revision. Never include credentials, private endpoints or full observation logs without checking their contents.

Useful first contributions: portable data preprocessing, CPU latency measurements, smaller action networks, and controlled teacher/student comparisons. Please describe one measurable question per experiment, freeze train/development/evaluation splits before model selection, and publish seeds and artifact hashes.

Do not use test demonstrations for training. Privileged training labels must be declared; delivered policies must use only official observations and their own command history. Keep the evaluation environment fixed across policies. Protocol smoke checks, offline loss, local closed-loop results and official results are different kinds of evidence.

Keep `tree/` unchanged when improving the release tooling: it preserves historical artifact identities. Develop new policies or trainers in new versioned paths. Use a new empty output directory for every training candidate. Do not overwrite released checkpoints.

```bash
python -m pip install -e ".[test]"
python -m pytest
```

Submit a focused PR with the concrete behavior changed and validation performed. Contributions to team-authored code use MIT; third-party notices must be preserved.
