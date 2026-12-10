# Research roadmap

Released baseline: structured RAX teacher/retargeting, demonstration-trained skill selector and executor, classical visual perception, NumPy inference. This is not yet an autonomous evolution system.

1. **Reproduction:** portable raw-data preprocessing, explicit frozen splits and data manifests; reproduce the released training recipe before comparing new methods.
2. **Compression:** sweep selector/executor size and chunk length. Compare CPU latency, parameter count, and paired closed-loop success at identical environment settings. The smallest acceptable model is an experimental outcome.
3. **Improvement beyond the teacher:** collect corrections or generate improved training-only labels, train students, evaluate on a fixed held-out suite, and accept candidates only with recorded evidence. Demonstration imitation alone does not imply improvement over RAX.

For a first research comparison, preregister RAX teacher vs existing RAX-AM vs one correction-trained student; use matched seeds, no test-data selection, and task-level failures with confidence intervals. Include an equal-data control and a no-retargeting ablation. Do not tune simulator physics separately for each candidate.

Issues and PRs are welcome for any of these concrete steps. No claimed teacher-surpassing result exists in this release.
