"""Adversarial review: count back-gripper events in the 7 validation demos (validation split only, asserted)."""
import json, pathlib
import numpy as np
R = pathlib.Path("/nvme4/tower-challenge-training/comparison")
s = json.loads((R / "data_protocol.json").read_text())["split"]
for e in s["validation"]:
    assert e not in s["test"]
    a = np.load(R / "prepared" / e / "actions.npy")[:, :16]
    closed, ev = None, []
    for i, x in enumerate(a):
        g = float(x[15])
        if closed is None:
            closed = g < 0.06; continue
        if not closed and g < 0.05: closed = True; ev.append((i, "c"))
        elif closed and g > 0.07: closed = False; ev.append((i, "o"))
    print(e[8:14], len(a), ev)
