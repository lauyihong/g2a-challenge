#!/usr/bin/env python3
"""Dashboard 2026-10-15 media builder: end-state sprites and transcoded videos.

LOCAL SIMULATION RESULTS ONLY - these are not official scores.

Contract: dashboard_20261015/SCHEMA.md (identifiers, file formats, privacy rule).

Runs on the training server from <training root>/evaluation/dashboard_20261015/ with the
training venv python (PIL + numpy) and the static ffmpeg/ffprobe in /usr/local/bin.

Reads (read-only, never modified):
  evaluation/pi05_v3_20261014/closed_loop_full/<tag>/calibrated/s<seed>/<scene>/
  evaluation/pi05_v3_20261014/closed_loop/<tag>/calibrated/s<seed>/<scene>/
  evaluation/pi05_v2_20261013/closed_loop/<tag>/calibrated/[s<seed>/]<scene>/
  evaluation/pi05_v2_20261013/closed_loop_round2/<tag>/calibrated/[s<seed>/]<scene>/
  evaluation/pi05_v2_20261013/closed_loop_seeds/<tag>/c<chunk>/s<seed>/<scene>/
  (only episodes whose summary.json says environment == "calibrated"; each needs summary.json + rollout.mp4)

Writes only inside this script's directory:
  media/sprites/<run_id>.jpg, media/videos/<episode_key>.mp4,
  data/sprites_manifest.json, data/videos_media.json, work/ (frames, plan, logs).

Usage:  python make_media.py plan | sprites | videos | all   [--jobs N]
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.dirname(HERE)                      # <training root>/evaluation
ROOT = os.path.dirname(EVAL)                      # <training root>
FFMPEG = shutil.which("ffmpeg", path="/usr/local/bin") or "ffmpeg"
FFPROBE = shutil.which("ffprobe", path="/usr/local/bin") or "ffprobe"

ENV = "mujoco_cal"
DEFAULT_CHUNK = 16

# Scan order = preference order when the same (run, seed, scene) appears in several places.
# (Known case: pi05_v2 closed_loop seed 42 episodes were copied verbatim into pi05_v3 closed_loop/s42.)
SOURCES = [
    # (relative dir holding <tag> folders, alternative glob-ish patterns below <tag>)
    ("evaluation/pi05_v3_20261014/closed_loop_full", [("calibrated", "s*", "*")]),
    ("evaluation/pi05_v3_20261014/closed_loop", [("calibrated", "s*", "*")]),
    ("evaluation/pi05_v2_20261013/closed_loop", [("calibrated", "*"), ("calibrated", "s*", "*")]),
    ("evaluation/pi05_v2_20261013/closed_loop_round2", [("calibrated", "*"), ("calibrated", "s*", "*")]),
    ("evaluation/pi05_v2_20261013/closed_loop_seeds", [("c*", "s*", "*")]),
]

VIDEO_TIERS = {
    1: ["pi05v2_A_long_s42_20261013__final",
        "pi05v3_G_events_s42_20261014__final",
        "pi05v3_G_events_s42_20261014__final__hold100"],
    2: ["pi05v3_G_events_s43_20261014__final",
        "pi05v3_G_events_s43_20261014__final__hold100",
        "pi05v3_Gpad_events_s42_20261014__final"],
}
VIDEO_PROTOCOL = "full_210"
VIDEO_SEED = 0
VIDEO_CRFS = [30, 32, 34, 36, 38]          # 32/34 per spec; 36/38 only as a flagged last resort
VIDEO_MAX_BYTES = 2_000_000
SPRITE_CELL_W = 320
SPRITE_MAX_BYTES = 1_500_000
SPRITE_QUALITIES = [80, 74, 68, 62, 56, 50, 44, 38]
GREY = (128, 128, 128)

OUT_SPRITES = os.path.join(HERE, "media", "sprites")
OUT_VIDEOS = os.path.join(HERE, "media", "videos")
OUT_DATA = os.path.join(HERE, "data")
WORK = os.path.join(HERE, "work")


def run_id_for(protocol, tag, chunk, env=ENV):
    return "r" + hashlib.sha1(f"{env}|{protocol}|{tag}|c{chunk}".encode("utf-8")).hexdigest()[:10]


def episode_key(rid, seed, scene):
    return f"{rid}_s{seed}_{scene}"


def match(name, pat):
    if pat == "*":
        return True
    if pat.endswith("*"):
        return name.startswith(pat[:-1])
    return name == pat


def walk(base, pats):
    """Yield directories under base matching the per-level patterns."""
    if not pats:
        yield base
        return
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return
    for n in names:
        p = os.path.join(base, n)
        if os.path.isdir(p) and match(n, pats[0]):
            yield from walk(p, pats[1:])


def load_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def scan():
    """Return (runs, warnings). runs: run_id -> dict with episodes keyed by (seed, scene)."""
    runs = {}
    warnings = []
    dups = []
    for rel_base, alts in SOURCES:
        base = os.path.join(ROOT, rel_base)
        if not os.path.isdir(base):
            warnings.append(f"missing source dir {rel_base}")
            continue
        for tag in sorted(os.listdir(base)):
            tag_dir = os.path.join(base, tag)
            if not os.path.isdir(tag_dir):
                continue
            seen_eps = set()
            for ep in (e for pats in alts for e in walk(tag_dir, pats)):
                if ep in seen_eps:
                    continue
                seen_eps.add(ep)
                sj, mp4 = os.path.join(ep, "summary.json"), os.path.join(ep, "rollout.mp4")
                if not (os.path.isfile(sj) and os.path.isfile(mp4)):
                    continue
                rel_ep = os.path.relpath(ep, ROOT)
                s = load_json(sj)
                cj = os.path.join(ep, "config.json")
                c = load_json(cj) if os.path.isfile(cj) else {}
                envname = s.get("environment", c.get("environment"))
                if envname != "calibrated":
                    continue
                # seed: summary -> config -> s<seed> folder
                seed = s.get("base_seed", c.get("base_seed"))
                if seed is None:
                    m = re.fullmatch(r"s(\d+)", os.path.basename(os.path.dirname(ep)))
                    seed = int(m.group(1)) if m else None
                if seed is None:
                    warnings.append(f"no seed: {rel_ep}")
                    continue
                seed = int(seed)
                m = re.fullmatch(r"s(\d+)", os.path.basename(os.path.dirname(ep)))
                if m and int(m.group(1)) != seed:
                    warnings.append(f"seed folder/summary mismatch: {rel_ep} summary={seed}")
                chunk = int(s.get("chunk", DEFAULT_CHUNK))
                if "chunk" not in s and "chunk" in c and int(c["chunk"]) != chunk:
                    warnings.append(f"summary has no chunk but config chunk={c['chunk']}: {rel_ep}")
                scene = str(s.get("scene", os.path.basename(ep)))
                if scene != os.path.basename(ep):
                    warnings.append(f"scene folder/summary mismatch: {rel_ep} summary={scene}")
                full = s.get("full_run") is True and float(s.get("seconds", 0.0)) >= 209.9
                protocol = "full_210" if full else "early_stop"
                rid = run_id_for(protocol, tag, chunk)
                r = runs.setdefault(rid, {"run_id": rid, "env": ENV, "protocol": protocol, "tag": tag,
                                          "chunk": chunk, "episodes": {}, "sources": [], "dup_cells": 0,
                                          "dup_differ": 0})
                # source = env-level folder relative to the training root, e.g.
                # evaluation/pi05_v3_20261014/closed_loop_full/<tag>/calibrated
                src = "/".join([rel_base, tag, os.path.relpath(ep, tag_dir).split(os.sep)[0]])
                if src not in r["sources"]:
                    r["sources"].append(src)
                key = (seed, scene)
                if key in r["episodes"]:
                    first = r["episodes"][key]
                    same = os.path.getsize(first["mp4"]) == os.path.getsize(mp4) and md5(first["mp4"]) == md5(mp4)
                    r["dup_cells"] += 1
                    if not same:
                        r["dup_differ"] += 1
                    dups.append((rid, seed, scene, os.path.relpath(first["dir"], ROOT), rel_ep, same))
                    continue
                r["episodes"][key] = {"seed": seed, "scene": scene, "dir": ep, "mp4": mp4,
                                      "seconds": float(s.get("seconds", 0.0))}
    return runs, warnings, dups


def plan(verbose=True):
    runs, warnings, dups = scan()
    rows = []
    for rid, r in sorted(runs.items(), key=lambda kv: (kv[1]["tag"], kv[1]["protocol"], kv[1]["chunk"])):
        seeds = sorted({k[0] for k in r["episodes"]})
        scenes = sorted({k[1] for k in r["episodes"]})
        rows.append({"run_id": rid, "protocol": r["protocol"], "tag": r["tag"], "chunk": r["chunk"],
                     "n": len(r["episodes"]), "seeds": seeds, "scenes": scenes,
                     "dup_cells": r["dup_cells"], "dup_differ": r["dup_differ"], "sources": r["sources"]})
    if verbose:
        print(f"{'run_id':12} {'protocol':10} {'chunk':>5} {'n':>4} {'dup':>4}  tag / seeds / sources")
        for x in rows:
            print(f"{x['run_id']:12} {x['protocol']:10} {x['chunk']:>5} {x['n']:>4} {x['dup_cells']:>4}  {x['tag']}")
            print(f"{'':40}seeds={x['seeds']} scenes={len(x['scenes'])}")
            for s in x["sources"]:
                print(f"{'':40}src {s}")
        print(f"runs={len(rows)} episodes={sum(x['n'] for x in rows)} dup_cells={len(dups)} "
              f"dup_differ={sum(1 for d in dups if not d[5])}")
        for w in warnings:
            print("WARN", w)
    os.makedirs(WORK, exist_ok=True)
    with open(os.path.join(WORK, "plan.json"), "w", encoding="utf-8") as f:
        json.dump({"runs": rows, "warnings": warnings,
                   "dups": [{"run_id": d[0], "seed": d[1], "scene": d[2], "kept": d[3], "dropped": d[4],
                             "identical": d[5]} for d in dups]}, f, indent=1)
    return runs


def sh(cmd, **kw):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)


def nice(cmd):
    return ["nice", "-n", "10"] + cmd


def last_frame(mp4, out_png):
    """Decode the final ~1 s and keep overwriting one image, so the file ends as the true last frame."""
    if (os.path.isfile(out_png) and os.path.getsize(out_png) > 0
            and os.path.getmtime(out_png) >= os.path.getmtime(mp4)):
        return True                     # cached frame is newer than the rollout it came from
    tmp = out_png + ".tmp.png"
    for pre in (["-sseof", "-1"], []):
        cmd = nice([FFMPEG, "-nostdin", "-y", "-v", "error", *pre, "-i", mp4, "-an", "-update", "1",
                    "-f", "image2", tmp])
        p = sh(cmd)
        if p.returncode == 0 and os.path.isfile(tmp) and os.path.getsize(tmp) > 0:
            os.replace(tmp, out_png)
            return True
    if os.path.exists(tmp):
        os.remove(tmp)
    return False


def build_sprites(runs, jobs):
    from PIL import Image
    os.makedirs(OUT_SPRITES, exist_ok=True)
    os.makedirs(OUT_DATA, exist_ok=True)
    frames_dir = os.path.join(WORK, "frames")
    tasks = []
    for rid, r in runs.items():
        d = os.path.join(frames_dir, rid)
        os.makedirs(d, exist_ok=True)
        for (seed, scene), e in r["episodes"].items():
            e["png"] = os.path.join(d, f"s{seed}_{scene}.png")
            tasks.append(e)
    print(f"extracting {len(tasks)} last frames with {jobs} workers ...", flush=True)
    with ThreadPoolExecutor(jobs) as ex:
        ok = list(ex.map(lambda e: last_frame(e["mp4"], e["png"]), tasks))
    failed = [os.path.relpath(t["dir"], ROOT) for t, o in zip(tasks, ok) if not o]
    for f in failed:
        print("FRAME-FAIL", f)

    manifest = {}
    total = 0
    for rid, r in sorted(runs.items(), key=lambda kv: (kv[1]["tag"], kv[1]["protocol"], kv[1]["chunk"])):
        eps = r["episodes"]
        cols = sorted({k[1] for k in eps})
        rows = sorted({k[0] for k in eps})
        imgs = {}
        sizes = Counter()
        for key, e in eps.items():
            if os.path.isfile(e.get("png", "")):
                im = Image.open(e["png"]).convert("RGB")
                imgs[key] = im
                sizes[im.size] += 1
        if not imgs:
            print("SPRITE-SKIP (no frames)", rid, r["tag"])
            continue
        (w0, h0), _ = sizes.most_common(1)[0]
        cell_w = SPRITE_CELL_W
        cell_h = int(round(cell_w * h0 / w0))
        cell_h += cell_h % 2
        if len(sizes) > 1:
            print(f"WARN {rid}: mixed source sizes {dict(sizes)}; all resized to {cell_w}x{cell_h}")
        sheet = Image.new("RGB", (cell_w * len(cols), cell_h * len(rows)), GREY)
        for (seed, scene), im in imgs.items():
            cell = im.resize((cell_w, cell_h), Image.LANCZOS)
            sheet.paste(cell, (cols.index(scene) * cell_w, rows.index(seed) * cell_h))
        out = os.path.join(OUT_SPRITES, f"{rid}.jpg")
        tmp = out + ".tmp"
        q_used = None
        for q in SPRITE_QUALITIES:
            sheet.save(tmp, "JPEG", quality=q, optimize=True, progressive=True)
            if os.path.getsize(tmp) <= SPRITE_MAX_BYTES:
                q_used = q
                break
        os.replace(tmp, out)
        nbytes = os.path.getsize(out)
        total += nbytes
        if q_used is None:
            print(f"WARN {rid}: sprite still {nbytes} B at lowest quality")
        manifest[rid] = {"file": f"sprites/{rid}.jpg", "cell_w": cell_w, "cell_h": cell_h,
                         "cols": cols, "rows": rows, "tag": r["tag"], "protocol": r["protocol"],
                         "chunk": r["chunk"], "n_cells_filled": len(imgs)}
        print(f"sprite {rid} {r['protocol']:10} c{r['chunk']:<3} {len(rows)}x{len(cols)} "
              f"filled={len(imgs)}/{len(rows) * len(cols)} q={q_used} {nbytes} B  {r['tag']}", flush=True)
    with open(os.path.join(OUT_DATA, "sprites_manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"sprites={len(manifest)} total_bytes={total} frame_failures={len(failed)}")
    return manifest


def probe(path):
    p = sh([FFPROBE, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames",
            "-show_entries", "format=duration,size", "-of", "json", path])
    if p.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {p.stderr.strip()[:200]}")
    j = json.loads(p.stdout)
    st = j["streams"][0]
    fps = float(Fraction(st.get("avg_frame_rate") or st["r_frame_rate"]))
    return {"width": int(st["width"]), "height": int(st["height"]), "fps": fps,
            "duration": float(j["format"]["duration"]), "bytes": int(j["format"]["size"])}


def transcode(job):
    src, out = job["mp4"], job["out"]
    orig = probe(src)
    tmp = out + ".tmp.mp4"
    result = None
    for crf in VIDEO_CRFS:
        cmd = nice([FFMPEG, "-nostdin", "-y", "-v", "error", "-i", src, "-vf", "scale=960:-2",
                    "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
                    "-threads", "4", "-an", "-movflags", "+faststart", tmp])
        p = sh(cmd)
        if p.returncode != 0:
            raise RuntimeError(f"ffmpeg failed {job['k']}: {p.stderr.strip()[:300]}")
        if os.path.getsize(tmp) <= VIDEO_MAX_BYTES:
            result = crf
            break
    if result is None:
        result = VIDEO_CRFS[-1]
        job["warn"] = f"still > {VIDEO_MAX_BYTES} B at crf {result}"
    os.replace(tmp, out)
    # full decode check
    d = sh(nice([FFMPEG, "-nostdin", "-v", "error", "-i", out, "-f", "null", "-"]))
    decode_ok = d.returncode == 0 and not d.stderr.strip()
    info = probe(out)
    job.update({"crf": result, "info": info, "orig": orig, "decode_ok": decode_ok,
                "decode_err": d.stderr.strip()[:300],
                "dur_ok": abs(info["duration"] - orig["duration"]) <= 0.5,
                "fps_ok": abs(info["fps"] - orig["fps"]) < 1e-6})
    return job


def build_videos(runs, jobs):
    os.makedirs(OUT_VIDEOS, exist_ok=True)
    os.makedirs(OUT_DATA, exist_ok=True)
    by_tag = defaultdict(list)
    for r in runs.values():
        if r["protocol"] == VIDEO_PROTOCOL:
            by_tag[r["tag"]].append(r)
    todo = []
    for tier, tags in sorted(VIDEO_TIERS.items()):
        for tag in tags:
            cands = by_tag.get(tag, [])
            if len(cands) != 1:
                raise SystemExit(f"tag {tag}: expected exactly one {VIDEO_PROTOCOL} run, found {len(cands)}")
            r = cands[0]
            eps = sorted((e for (seed, _), e in r["episodes"].items() if seed == VIDEO_SEED),
                         key=lambda e: e["scene"])
            if len(eps) != 7:
                raise SystemExit(f"tag {tag}: expected 7 seed-{VIDEO_SEED} scenes, found {len(eps)}")
            for e in eps:
                k = episode_key(r["run_id"], VIDEO_SEED, e["scene"])
                todo.append({"k": k, "run_id": r["run_id"], "tag": tag, "tier": tier, "mp4": e["mp4"],
                             "out": os.path.join(OUT_VIDEOS, f"{k}.mp4")})
    print(f"transcoding {len(todo)} videos with {jobs} parallel jobs ...", flush=True)
    done = []
    with ThreadPoolExecutor(jobs) as ex:
        for j in ex.map(transcode, todo):
            i = j["info"]
            flag = "" if (j["decode_ok"] and j["dur_ok"] and j["fps_ok"] and "warn" not in j) else "  <-- CHECK"
            print(f"T{j['tier']} {j['k']} crf={j['crf']} {i['width']}x{i['height']} {i['fps']:g}fps "
                  f"{i['duration']:.2f}s (orig {j['orig']['duration']:.2f}s) {i['bytes']} B "
                  f"decode={'ok' if j['decode_ok'] else 'FAIL'}{flag} {j.get('warn', '')}", flush=True)
            done.append(j)
    media = [{"k": j["k"], "run_id": j["run_id"], "tag": j["tag"], "tier": j["tier"],
              "file": f"videos/{j['k']}.mp4", "duration_s": round(j["info"]["duration"], 3),
              "fps": j["info"]["fps"], "width": j["info"]["width"], "height": j["info"]["height"],
              "bytes": j["info"]["bytes"], "crf": j["crf"]} for j in done]
    with open(os.path.join(OUT_DATA, "videos_media.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(media, f, indent=1)
        f.write("\n")
    with open(os.path.join(WORK, "videos_check.json"), "w", encoding="utf-8") as f:
        json.dump([{"k": j["k"], "tier": j["tier"], "crf": j["crf"], "bytes": j["info"]["bytes"],
                    "duration_s": j["info"]["duration"], "orig_duration_s": j["orig"]["duration"],
                    "orig_bytes": j["orig"]["bytes"], "fps": j["info"]["fps"], "orig_fps": j["orig"]["fps"],
                    "decode_ok": j["decode_ok"], "decode_err": j["decode_err"], "dur_ok": j["dur_ok"],
                    "fps_ok": j["fps_ok"], "warn": j.get("warn")} for j in done], f, indent=1)
    for tier in sorted(VIDEO_TIERS):
        sel = [m for m in media if m["tier"] == tier]
        print(f"tier {tier}: videos={len(sel)} bytes={sum(m['bytes'] for m in sel)}")
    bad = [j["k"] for j in done if not (j["decode_ok"] and j["dur_ok"] and j["fps_ok"])]
    print(f"videos={len(media)} verify_failures={len(bad)} {bad}")
    return media


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["plan", "sprites", "videos", "all"])
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--video-jobs", type=int, default=8)
    a = ap.parse_args()
    print("LOCAL SIMULATION RESULTS - NOT OFFICIAL SCORES", flush=True)
    runs = plan(verbose=True)
    if a.mode in ("sprites", "all"):
        build_sprites(runs, a.jobs)
    if a.mode in ("videos", "all"):
        build_videos(runs, a.video_jobs)


if __name__ == "__main__":
    main()
