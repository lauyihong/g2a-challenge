#!/usr/bin/env python
"""CPU check of the installed lerobot 0.6.1 MolmoAct2 normalization/state-token path for our layout.

State = back arm 7 joints + back gripper (q01/q99 from the 40 TRAIN episodes of comparison/prepared)
        + 2 event counters [since/300*2-1, releases-1] with identity stats (q01=-1, q99=1).
Checks: counters pass through unchanged; releases {-1,0,1} give distinct state tokens; since is monotone;
and how much of the train action/state mass the processor's [-1,1] clamp would cut (E1 did not clip actions).
Reads only split.train episodes (never test).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.molmoact2.processor_molmoact2 import (
    MolmoAct2ClampNormalizedProcessorStep,
    MolmoAct2MaskedNormalizerProcessorStep,
    _add_gripper_masks_to_stats,
    _build_discrete_state_string,
    _normalization_masks_from_stats,
)
from lerobot.lerobot_types import TransitionKey

B = Path("/nvme4/tower-challenge-training")
proto = json.loads((B / "comparison/data_protocol.json").read_text())
train = proto["split"]["train"]
st = np.concatenate([np.load(B / "comparison/prepared" / e / "state.npy", mmap_mode="r")[:, 8:16] for e in train])
ac = np.concatenate([np.load(B / "comparison/prepared" / e / "actions.npy", mmap_mode="r")[:, 8:16] for e in train])
out = {"n_train_episodes": len(train), "n_rows": int(len(st))}

def q(a):
    lo, hi = np.quantile(a, [0.01, 0.99], axis=0).astype(np.float32)
    return lo, hi

s_lo, s_hi = q(st)
a_lo, a_hi = q(ac)
out["action_q01"] = a_lo.round(5).tolist()
out["action_q99"] = a_hi.round(5).tolist()
out["state_q01"] = s_lo.round(5).tolist()
out["state_q99"] = s_hi.round(5).tolist()
out["frac_train_action_outside_q01q99_per_dim"] = (((ac < a_lo) | (ac > a_hi)).mean(0)).round(4).tolist()
out["frac_train_action_rows_any_dim_clamped"] = float(((ac < a_lo) | (ac > a_hi)).any(1).mean())
out["max_overshoot_normalized_per_dim"] = (np.maximum(np.abs(2 * (ac - a_lo) / (a_hi - a_lo) - 1) - 1, 0).max(0)).round(4).tolist()

one2 = np.ones(2, np.float32)
state_stats = {"q01": torch.tensor(np.concatenate([s_lo, -one2])), "q99": torch.tensor(np.concatenate([s_hi, one2])),
               "min": torch.tensor(np.concatenate([st.min(0), -one2])), "max": torch.tensor(np.concatenate([st.max(0), one2]))}
stats = {"observation.state": state_stats}
stats = _add_gripper_masks_to_stats(stats, None, normalize_gripper=True)
norm = MolmoAct2MaskedNormalizerProcessorStep(
    features={"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(10,))},
    norm_map={FeatureType.STATE: NormalizationMode.QUANTILES},
    stats=stats,
)
clamp = MolmoAct2ClampNormalizedProcessorStep(normalization_masks=_normalization_masks_from_stats(stats))

since = np.arange(0, 301)
rows = []
for rel in (0, 1, 2):
    for s in since:
        rows.append(np.concatenate([np.median(st, 0), [s / 300 * 2 - 1, rel - 1]]).astype(np.float32))
x = torch.tensor(np.stack(rows))
tr = {TransitionKey.OBSERVATION: {"observation.state": x}}
y = clamp(norm(tr))[TransitionKey.OBSERVATION]["observation.state"]
out["counter_identity_max_abs_err"] = float((y[:, 8:] - x[:, 8:]).abs().max())
tok = lambda v: int(round((max(-1.0, min(1.0, float(v))) + 1) / 2 * 255))  # noqa: E731
strings = [_build_discrete_state_string(r.numpy(), 256) for r in y]
ids = np.array([[int(t) for t in s.replace("<state_start>", "").replace("<state_end>", "").replace("<state_", " ").replace(">", "").split()] for s in strings])
rel_tokens = {int(r - 1): sorted(set(ids[i * 301:(i + 1) * 301, 9].tolist())) for i, r in enumerate((0, 1, 2))}
since_tokens = ids[:301, 8]
out["release_feature_to_token"] = rel_tokens
out["since_tokens_monotone_nondecreasing"] = bool(np.all(np.diff(since_tokens) >= 0))
out["since_tokens_distinct"] = int(len(set(since_tokens.tolist())))
out["since_token_examples"] = {int(s): int(since_tokens[s]) for s in (0, 1, 2, 3, 10, 100, 150, 299, 300)}
out["arm_state_token_range_on_median_state"] = ids[0, :8].tolist()
print(json.dumps(out, indent=1))
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
