# Dashboard data contract (2026-10-15)

Shared contract between `build_data.py` (results), `make_media.sh` (videos and sprites) and `index.html` (the page).
All outputs are plain JSON / JPEG / MP4. Local copies live in `dashboard_20261015/data/` and `dashboard_20261015/media/`;
the server working directory is `/nvme4/tower-challenge-training/evaluation/dashboard_20261015/` (Aliyun).

## Identifiers

- `env`: `mujoco_cal` (calibrated MuJoCo env), `isaac_v005`, `isaac_v006`.
  The frozen MuJoCo env is excluded (grasp diagnostics only).
- `protocol`: `early_stop` (episode ends shortly after the first local success) or `full_210`
  (runs the whole 210 s, judged at the end). Decide it from each episode's own summary (`full_run` and `seconds >= 209.9`),
  never from the folder name. Isaac replica runs are always `full_210`.
- `run_id` = `"r" + sha1(f"{env}|{protocol}|{tag}|c{chunk}").hexdigest()[:10]`.
  `tag` is the result folder name, e.g. `pi05v3_G_events_s42_20261014__final__hold100`. `chunk` defaults to 16.
- `episode_key` = `f"{run_id}_s{seed}_{scene}"`, e.g. `r0123abcd45_s0_000046`.

## data/models.json — list

```
{ "id": "m_...", "tag": "...", "label": "G42+hold", "family": "G42", "checkpoint": "final"|"best",
  "step": 15000, "wrapper": "none"|"hold100"|"mean8"|"medoid8"|"reject8", "chunk": 16,
  "group": "current"|"history", "order": 10, "note": "one line in Chinese" }
```
`id` = `"m_" + sha1(f"{tag}|c{chunk}")[:10]`. One entry per (tag, chunk).

## data/runs.json — list (one per env x protocol x tag x chunk)

```
{ "id": run_id, "model_id": "m_...", "env": "...", "protocol": "...",
  "seeds": [0,42,...], "scenes": ["000021",...],
  "n_requested": 42, "n_completed": 42,
  "thresholds": [5,10,12,15],            // thresholds with real per-episode values in this run
  "rule": "Chinese one-line success rule for this env/protocol",
  "sources": ["evaluation/pi05_v3_20261014/closed_loop_full/<tag>/calibrated"],   // relative paths only
  "sprite": null | { "file": "sprites/<run_id>.jpg", "cell_w": 320, "cell_h": 136,
                     "cols": ["000021",...], "rows": [0,42,...] },   // filled by make_media manifest
  "rows": [ {
     "k": episode_key, "seed": 0, "scene": "000046", "seconds": 210.0,
     "ok": {"5": bool|null, "10": bool|null, "12": bool|null, "15": bool|null},   // null = not available
     "xy_mm": [b1, b2] | null,           // final xy error of the two placed blocks, 1 decimal
     "first_success_s": float|null,      // first time the local rule held (null = never)
     "lost": bool|null,                  // succeeded at some point but not at the end (full_210 only)
     "closes_after_r2": int|null,        // back-gripper close commands after the 2nd release (null in early_stop)
     "releases_s": [r1, r2, ...],        // times (s) the back-gripper command crossed 60 mm upwards
     "other_moved": int|null,            // non-target blocks moved > 10 mm
     "video": false                      // true when a video doc exists (set by the merge step)
  } ],
  "summary": { "15": {"k": 7, "n": 42}, "10": {...}, ... }     // for reconciliation; page recomputes
}
```
Success rule for `mujoco_cal` + `full_210`: both target blocks xy error strictly below the threshold, z error < 10 mm,
upright_z > 0.94 for both (same as `pi05_v3_20261014/full_summary.py`). For `early_stop` use the stored local success for
15 mm and recompute other thresholds from unrounded values with strict `<` plus the z / upright checks; if that is not
possible from the stored files, set the value to null rather than guessing.

## data/official.json

```
{ "scope": "...", "episodes": [ { "i": 1, "ran_to_210s": true, "releases_s": [24.0, 49.4],
   "closes_after_r2": 5, "empty_closes": 5, "first_empty_close_s": 71.6 } ] }
```
No connection ids, trial ids, timestamps, hosts or URLs.

## data/videos.json — list

```
{ "k": episode_key, "run_id": "...", "file": "videos/<episode_key>.mp4", "duration_s": 210.0, "fps": 5,
  "width": 960, "height": 408, "bytes": 1234567,
  "events": {"release1_s": 24.1, "release2_s": 49.5, "first_success_s": 60.2, "end_s": 210.0},
  "rerun": false }
```

## data/meta.json

```
{ "refresh_id": "20261015T0100Z", "built_utc": "...", "counts": {...}, "sources": {"name": "mtime utc", ...} }
```

## Privacy (hard rule)

Outputs must not contain: hostnames, IP addresses, ports, `ws://` / `http` URLs, connection or trial ids (UUIDs),
key paths, anything from `submission/*PRIVATE*`, tunnel domains. Paths in `sources` are relative to the training root.
