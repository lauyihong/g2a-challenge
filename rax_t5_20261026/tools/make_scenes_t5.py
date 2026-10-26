"""Scene manifests for the Task5 program (rax-t5-20261026). A scene = (variant, demo initial state, robustness case,
seed); tower_lab samples the case parameters from numpy default_rng(seed) at reset (the harness re-seeds env._rng per
scene), so a scene is reproducible and identical for every policy.

  explore_t5_v1 : TRAIN demo bases (never the template), all 9 tower_lab cases; development only.
  dev_t5_v1     : VALIDATION demo bases, the 8 perturbed cases x 2 + nominal x 2 = 18 scenes per variant; frozen before
                  any program run on it; used only for the pre-registered comparison (never for development).
Lighting (official case 10) is not implemented in tower_lab and is therefore absent.
usage: python make_scenes_t5.py OUT_DIR
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, '/root/autodl-tmp/isaaclab_tower/src')
from tower_lab import assets as A  # noqa: E402

VARIANTS = ('task5-2_tower_insertion_2', 'task5-3_tower_insertion_3')
CASES = ('nominal', 'lightweight', 'heavy', 'uneven', 'slippery', 'high_friction', 'shifted', 'irregular', 'combined')
TEMPLATES = {'task5-2_tower_insertion_2': 'episode_000071_20260914T141147Z_0b564e0c',
             'task5-3_tower_insertion_3': 'episode_000003_20260914T152644Z_19091492'}


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, split, seed0, reps in (('explore_t5_v1', 'train', 2610260000, 2), ('dev_t5_v1', 'validation', 2610261000, 2)):
        man = {}
        for vi, v in enumerate(VARIANTS):
            eps = [e for e in sorted(A.list_episodes(v, (split,))) if e != TEMPLATES[v]]
            scenes, n = [], 0
            for r in range(reps):
                for c in CASES:
                    scenes.append(dict(name=f'{c}_{r:02d}', episode=eps[n % len(eps)], case=c, seed=seed0 + 100 * vi + n))
                    n += 1
            man[v] = scenes
        p = out / f'{name}.json'
        p.write_text(json.dumps(dict(name=name, split=split, cases=CASES, scenes=man), indent=1))
        print(name, hashlib.sha256(p.read_bytes()).hexdigest(), {v: len(s) for v, s in man.items()})


if __name__ == '__main__':
    main(sys.argv[1])
