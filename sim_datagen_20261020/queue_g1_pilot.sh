#!/bin/bash
# D1 physics-only queue (no rendering): I3 A/B + determinism control + pilot teacher pass 1.  Bounded, sequential.
set -u
D=/root/autodl-tmp/tower_sim/datagen_20261020
cd $D
S=scenes_train_rand_v1_candidates
python3 - <<'PY'
import json, pathlib
S = pathlib.Path('scenes_train_rand_v1_candidates')
names = sorted(p.stem for p in S.glob('tr_*.json'))
pick = lambda case, k: [n for n in names if f'_{case}_' in n][::7][:k]
i3 = pick('nominal_exact', 2) + pick('shifted', 2) + pick('irregular', 2) + pick('combined', 2)
pilot = pick('nominal_jitter', 4) + pick('shifted', 4)[::-1] + pick('irregular', 4)[::-1] + pick('combined', 4)[::-1]
pathlib.Path('lists').mkdir(exist_ok=True)
pathlib.Path('lists/i3.json').write_text(json.dumps([str(S / f'{n}.json') for n in i3]))
pathlib.Path('lists/pilot16.json').write_text(json.dumps([str(S / f'{n}.json') for n in pilot]))
print('lists', len(i3), len(pilot))
PY
./run_gen.sh logs/i3_A.log 5400 --mode teach --scenes lists/i3.json --out runs/i3_A_norebuild --no-rebuild || exit 1
./run_gen.sh logs/i3_B.log 5400 --mode replay --scenes lists/i3.json --out runs/i3_B_rebuild_replay --replay-dir runs/i3_A_norebuild/records || exit 1
./run_gen.sh logs/i3_C.log 5400 --mode replay --scenes lists/i3.json --out runs/i3_C_norebuild_replay --replay-dir runs/i3_A_norebuild/records --no-rebuild || exit 1
./run_gen.sh logs/pilot_p1.log 7200 --mode teach --scenes lists/pilot16.json --out runs/pilot16_p1
echo QUEUE_DONE $(date -u)
