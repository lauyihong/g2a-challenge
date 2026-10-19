"""CPU unit tests of the two 2026-10-15 user decisions: the prompt rule (mt_prompt.py) and the training-only lighting
augmentation (train_mt.py). Pieces of train_mt.py are extracted with ast (train_mt is not imported, openpi/jax are not
imported); mt_prompt.py is loaded by path. Fixtures are in memory only; nothing is written.
Usage (server): comparison/vendor/openpi/.venv/bin/python -B -I comparison_mt/unit_test_mt_prompt_aug.py \
                    comparison_mt/train_mt.py comparison_mt/mt_prompt.py"""
import ast
import importlib.util
import math
import sys
import types
from pathlib import Path

import numpy as np

SRC = Path(sys.argv[1]).read_text()
TREE = ast.parse(SRC)
_spec = importlib.util.spec_from_file_location('mt_prompt', sys.argv[2])
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)
TOKENIZER = Path('/nvme4/tower-challenge-training/comparison_mt/openpi-cache/big_vision/paligemma_tokenizer.model')

results = {}


def check(name, cond, detail=''):
    results[name] = bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {detail}' if detail else ''), flush=True)


def raises(fn, *a, exc=(ValueError, TypeError)):
    try:
        fn(*a)
    except exc:
        return True
    return False


# ===================================================================================================== prompt rule
# Independent copy of the official texts (docs page task-prompts, fetched 2026-10-15T03:27Z) and of the rule.
DOCS = {
    1: 'Use both arms cooperatively to transfer the Jenga tower to the designated target position.',
    2: 'Use both arms cooperatively to transfer the cross-shaped Jenga tower to the designated target position.',
    3: 'Use both arms cooperatively to stack the Jenga blocks vertically at the designated target position.',
    4: 'Push the designated block from the full-layer Jenga tower while preserving the required tower structure.',
    5: 'Use both arms to insert a block into the designated empty slot of the two-block Jenga tower.',
}
IDS = {1: 'tower_transfer', 2: 'cross_tower_transfer', 3: 'vertical_stacking', 4: 'full_tower_pushdown', 5: 'tower_insertion'}
EXPECTED = {f'task{f}-{n}_{IDS[f]}_{n}': DOCS[f] + {2: ' (two-layer variant)', 3: ' (three-layer variant)'}[n]
            for f in range(1, 6) for n in (2, 3)}
TRAINING_SIX = ['task1-2_tower_transfer_2', 'task1-3_tower_transfer_3', 'task2-2_cross_tower_transfer_2',
                'task2-3_cross_tower_transfer_3', 'task3-2_vertical_stacking_2', 'task3-3_vertical_stacking_3']

check('prompt_ten_official_variants', sorted(P.OFFICIAL_VARIANTS) == sorted(EXPECTED) and len(P.OFFICIAL_VARIANTS) == 10)
check('prompt_training_six_are_official', set(TRAINING_SIX) <= set(P.OFFICIAL_VARIANTS))
check('prompt_official_instruction_exact', P.OFFICIAL_INSTRUCTION == {f'task{f}': t for f, t in DOCS.items()})
for v, want in EXPECTED.items():
    got_train = P.training_prompt(v)
    got_rule = P.prompt_for(v, P.OFFICIAL_INSTRUCTION[P.family(v)])
    check(f'prompt_{v}', got_train == want and got_rule == want and P.prompt_table()[v] == want, repr(got_train))
check('prompt_suffix_by_layer', all(P.layer_suffix(v) == (' (two-layer variant)' if v.endswith('_2') else ' (three-layer variant)')
                                    and P.layers(v) == v[-1] and P.family(v) == v[:5] for v in EXPECTED))
check('prompt_all_ten_distinct', len(set(P.prompt_table().values())) == 10)
check('prompt_six_training_distinct', len({P.training_prompt(v) for v in TRAINING_SIX}) == 6)
# Serving: observation["instruction"] verbatim (no strip, no rewrite) + the suffix of observation["task_variant"].
served = '  Some served instruction_with_underscore.\n'
check('prompt_serving_verbatim', P.prompt_for('task2-3_cross_tower_transfer_3', served) == served + ' (three-layer variant)')
check('prompt_serving_official_equals_training', all(P.prompt_for(v, DOCS[int(v[4])]) == P.training_prompt(v) for v in EXPECTED))
bad_variants = ['task6-2_middle_block_extraction_2', 'task3-2_vertical_stacking_3', 'task3-3_vertical_stacking_2',
                'Task3-2_vertical_stacking_2', ' task3-2_vertical_stacking_2', 'task3-2_vertical_stacking_2 ',
                'task3-2_vertical_stacking_2\n', 'task3-2', 'task3-2_vertical_stacking', 'vertical_stacking_2', '',
                'TESTONLY_task3-2_A', 'task3-4_vertical_stacking_4', 'task3-2_tower_transfer_2', None, 32,
                b'task3-2_vertical_stacking_2', ['task3-2_vertical_stacking_2']]
check('prompt_bad_variants_raise', all(raises(P.prompt_for, v, DOCS[3]) and raises(P.training_prompt, v)
                                       and raises(P.family, v) for v in bad_variants),
      f'{len(bad_variants)} ids')
check('prompt_bad_variant_is_ValueError_or_TypeError_only',
      all(raises(P.prompt_for, v, DOCS[3], exc=(ValueError,)) for v in bad_variants if isinstance(v, str))
      and all(raises(P.prompt_for, v, DOCS[3], exc=(TypeError,)) for v in bad_variants if not isinstance(v, str)))
bad_instructions = [None, '', '   ', '\n\t', 5, b'Use both arms', ['x']]
check('prompt_bad_instructions_raise', all(raises(P.prompt_for, 'task3-2_vertical_stacking_2', i) for i in bad_instructions))
# Report helper: never alters the prompt, flags any difference from the official text.
c_ok = P.check_instruction('task1-3_tower_transfer_3', DOCS[1])
c_ws = P.check_instruction('task1-3_tower_transfer_3', DOCS[1] + ' ')
c_other = P.check_instruction('task1-3_tower_transfer_3', DOCS[2])
c_ds = P.check_instruction('task3-2_vertical_stacking_2', 'Transfer 2 aligned single blocks onto the destination '
                                                         'foundation, keeping their centers vertically aligned.')
c_case = P.check_instruction('task3-3_vertical_stacking_3', DOCS[3].lower())
c_none = P.check_instruction('task3-3_vertical_stacking_3', None)
check('check_official_matches', c_ok['matches_official'] is True and 'first_difference_at' not in c_ok)
check('check_trailing_space_reported', c_ws['matches_official'] is False and c_ws['equal_after_strip'] is True
      and c_ws['first_difference_at'] == len(DOCS[1]))
check('check_other_family_reported', c_other['matches_official'] is False
      and c_other['official_instruction_of_other_variant'] == ['task2-2_cross_tower_transfer_2', 'task2-3_cross_tower_transfer_3'])
check('check_dataset_instruction_reported', c_ds['matches_official'] is False and not c_ds['equal_ignoring_case_and_whitespace'])
check('check_case_reported', c_case['matches_official'] is False and c_case['equal_ignoring_case_and_whitespace'] is True)
check('check_non_str_reported', c_none['matches_official'] is False and c_none['served_type'] == 'NoneType')
check('check_bad_variant_raises', raises(P.check_instruction, 'task6-2_x_2', DOCS[1])
      and raises(P.check_instruction, None, DOCS[1]) and raises(P.check_instruction, ' task1-2_tower_transfer_2', DOCS[1]))
# For an official id check_instruction only reports, whatever the served instruction is (docstring contract).
odd = [np.array([DOCS[1]]), np.array([DOCS[1], DOCS[2]]), DOCS[1].encode(), {'text': DOCS[1]}, [DOCS[1]], 3.5, '', '  ']
try:
    odd_reports = [P.check_instruction('task1-2_tower_transfer_2', x) for x in odd]
    odd_ok = all(r['matches_official'] is False and r['official_instruction_of_other_variant'] == [] for r in odd_reports)
except Exception as exc:  # noqa: BLE001
    odd_ok, odd_reports = False, repr(exc)
check('check_official_id_never_raises_on_odd_instruction', odd_ok, f'{len(odd)} inputs')
imports = [n for n in ast.walk(ast.parse(Path(sys.argv[2]).read_text())) if isinstance(n, (ast.Import, ast.ImportFrom))]
check('mt_prompt_stdlib_only', [a.name for n in imports for a in n.names] == ['re'])

# Token counts with the PaliGemma tokenizer copy (pi0.5 format of openpi's PaligemmaTokenizer.tokenize, 18-dim state,
# worst case over state strings): every prompt fits max_token_len 128 with room.
try:
    import sentencepiece
    sp = sentencepiece.SentencePieceProcessor(model_proto=TOKENIZER.read_bytes())
    rng = np.random.default_rng(0)
    states = [np.zeros(18, int), np.full(18, 255), np.full(18, 100), *[rng.integers(0, 256, 18) for _ in range(200)]]
    table = {}
    for v in EXPECTED:
        text = P.training_prompt(v).strip().replace('_', ' ').replace('\n', ' ')
        table[v] = max(len(sp.encode(f'Task: {text}, State: {" ".join(map(str, s))};\nAction: ', add_bos=True))
                       for s in states)
        print(f'TOKENS {table[v]:>3}  {v:<32} {P.training_prompt(v)}', flush=True)
    check('prompt_tokens_below_128', max(table.values()) < 128, f'max {max(table.values())}')
except ImportError as exc:
    check('prompt_tokens_below_128', False, f'sentencepiece missing: {exc}')


# ============================================================================================ lighting augmentation
def extract(names, extra=None):
    ns = {'np': np, 'math': math, **(extra or {})}
    for node in TREE.body:
        if isinstance(node, ast.Assign):
            hit = any(isinstance(t, ast.Name) and t.id in names for t in node.targets)
        else:
            hit = isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
        if hit:
            exec(compile(ast.Module([node], []), 'train_mt.py', 'exec'), ns)
    missing = [n for n in names if n not in ns]
    assert not missing, missing
    return ns


class FakeObservation(types.SimpleNamespace):
    """M.Observation.from_dict's image conversion (uint8 -> x / 255 * 2 - 1 float32) with attribute access."""

    @classmethod
    def from_dict(cls, d):
        images = {k: (v.astype(np.float32) / 255.0 * 2.0 - 1.0 if v.dtype == np.uint8 else v) for k, v in d['image'].items()}
        return cls(images=images, image_masks=d['image_mask'], state=d['state'], tokenized_prompt=d['tokenized_prompt'],
                   tokenized_prompt_mask=d['tokenized_prompt_mask'])


KEYS = ['base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb']
M = types.SimpleNamespace(IMAGE_KEYS=KEYS, Observation=FakeObservation)
L = extract({'LIGHTING', 'LUMA_WEIGHTS', 'kelvin_to_rgb', 'rec601_luma', 'white_balance_gains', 'lighting_luminance',
             'apply_lighting', 'LightingAug', 'lighting_tb', 'lighting_batch_check'}, {'M': M})
cls = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == 'MTData')
meth = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
bns = {'np': np, 'HORIZON': 16, 'PAD': 14, 'M': M, 'apply_lighting': L['apply_lighting']}
for name in ('batch', 'sample_windows'):
    exec(compile(ast.Module([meth[name]], []), 'train_mt.py', 'exec'), bns)
LA, wb, apply = L['LightingAug'], L['white_balance_gains'], L['apply_lighting']

# Kelvin -> RGB gains, luminance-normalised (decision 2026-10-15: the official scene definition varies lighting
# intensity and colour temperature as separate factors, so T must change chromaticity only). Every expectation below
# is computed here from Tanner Helland's formulas evaluated by hand and Rec. 601 weights written out here, not from
# train_mt's LUMA_WEIGHTS / rec601_luma.
W601 = np.array([0.299, 0.587, 0.114])


def luma601(g):
    return np.asarray(g, np.float64) @ W601


k_grid = np.linspace(3000, 8500, 1101)
g_grid = wb(k_grid)
ref = L['kelvin_to_rgb'](np.array([3000.0, 6500.0, 8500.0]))
HELLAND = np.array([[255, 177.20, 109.92], [255, 254.11, 250.04], [214.74, 225.95, 255]])   # by hand: 3000/6500/8500 K
hand_gain = HELLAND / HELLAND[1]
hand_gain = hand_gain / luma601(hand_gain)[:, None]          # expected luminance-normalised gains at 3000 / 6500 / 8500 K
check('wb_neutral_6500_is_exactly_one', np.array_equal(wb(6500.0), np.ones(3))
      and np.array_equal(wb(np.array([3000.0, 6500.0]))[1], np.ones(3)))
check('wb_helland_reference_values', np.allclose(ref, HELLAND, atol=0.05), np.round(ref, 3).tolist())
check('wb_gains_reference_values', np.allclose(wb(np.array([3000.0, 6500.0, 8500.0])), hand_gain, rtol=0, atol=3e-4),
      f'3000 K {np.round(wb(3000.0), 4).tolist()} vs {np.round(hand_gain[0], 4).tolist()}, '
      f'8500 K {np.round(wb(8500.0), 4).tolist()} vs {np.round(hand_gain[2], 4).tolist()}')
k_rand = np.random.default_rng(1).uniform(3000, 8500, 100_000)
check('wb_luma_is_one_for_every_T', np.abs(luma601(g_grid) - 1).max() < 1e-12 and np.abs(luma601(wb(k_rand)) - 1).max() < 1e-12,
      f'max |luma - 1| {max(np.abs(luma601(g_grid) - 1).max(), np.abs(luma601(wb(k_rand)) - 1).max()):.1e}')
raw_grid = L['kelvin_to_rgb'](k_grid) / L['kelvin_to_rgb'](6500.0)          # the black-body fit's chromaticity
check('wb_chromaticity_of_black_body_fit', np.allclose(g_grid, raw_grid / luma601(raw_grid)[:, None], rtol=1e-12, atol=0)
      and np.allclose(g_grid / g_grid[:, :1], raw_grid / raw_grid[:, :1], rtol=1e-12, atol=0))
warm, cool = g_grid[k_grid < 6500], g_grid[k_grid > 6500]
check('wb_warm_below_6500', bool(np.all(warm[:, 0] > 1) and np.all(warm[:, 1] <= 1) and np.all(warm[:, 2] < 1)))
check('wb_cool_above_6500', bool(np.all(cool[:, 2] > 1) and np.all(cool[:, 2] > cool[:, 0])
                                 and np.all(g_grid[k_grid > 6900][:, 0] < 1)))
ratio_grid = g_grid[:, 2] / g_grid[:, 0]
# >= -1e-12: between 6600 and ~6690 K the fit's R and B are both clipped to 255, so B/R is constant there and the luma
# division leaves float noise of 2e-16
check('wb_blue_red_ratio_monotone', bool(np.all(np.diff(ratio_grid) >= -1e-12) and ratio_grid[-1] > 2.3 * ratio_grid[0]),
      f'B/R {ratio_grid[0]:.3f} -> {ratio_grid[-1]:.3f}')
check('wb_gain_range', abs(g_grid.min() - hand_gain[0, 2]) < 3e-4 and abs(g_grid.max() - hand_gain[0, 0]) < 3e-4
      and np.argmin(g_grid) == 2 and np.argmax(g_grid) == 0, f'[{g_grid.min():.4f}, {g_grid.max():.4f}] (B, R at 3000 K)')

# Sampled parameters: p, log-uniform brightness, uniform kelvin (200k draws)
N = 200_000
d = LA(0.5, 42).draw(N)
lb = np.log(d['brightness'])
lo, hi = math.log(0.25), math.log(2.0)


def ks_uniform(x, a, b):
    x = np.sort((x - a) / (b - a))
    n = len(x)
    return float(max(np.max(np.arange(1, n + 1) / n - x), np.max(x - np.arange(n) / n)))


frac = d['applied'].mean()
check('aug_fraction_applied_p05', abs(frac - 0.5) < 5 * math.sqrt(0.25 / N), f'{frac:.4f}')
check('aug_brightness_bounds', 0.25 <= d['brightness'].min() and d['brightness'].max() <= 2.0,
      f'[{d["brightness"].min():.4f}, {d["brightness"].max():.4f}]')
check('aug_brightness_log_uniform', ks_uniform(lb, lo, hi) < 0.005 and abs(lb.mean() - (lo + hi) / 2) < 0.006
      and abs(np.exp(lb.mean()) - math.sqrt(0.5)) < 0.005, f'KS {ks_uniform(lb, lo, hi):.4f}, geomean {np.exp(lb.mean()):.4f}')
check('aug_kelvin_uniform', 3000 <= d['kelvin'].min() and d['kelvin'].max() <= 8500 and ks_uniform(d['kelvin'], 3000, 8500) < 0.005
      and abs(d['kelvin'].mean() - 5750) < 15, f'mean {d["kelvin"].mean():.1f}')
check('aug_gains_are_brightness_x_wb', np.allclose(d['gains'], d['brightness'][:, None] * wb(d['kelvin']), rtol=0, atol=1e-12))
# Effective luminance factor brightness x luma(WB gains) (decision 2026-10-15: luminance-normalised gains): it IS the
# brightness factor. The numbers written to config.json (LightingAug.settings()['luminance']) against the log-uniform
# [0.25, 2] statistics in closed form computed here (geomean sqrt(0.25 x 2), mean 1.75 / ln 8, nothing outside
# [0.25, 2]) and against these 200k draws; the clipping note against the gain table computed here.
st = LA.settings(0.5, 42)
lum_cfg = st['luminance']
eff_cfg = lum_cfg['effective_luminance_factor']
wl_cfg = lum_cfg['white_balance_luma']
clip_cfg = lum_cfg['clipping']
w_draw = luma601(wb(d['kelvin']))
eff = d['brightness'] * w_draw
GEO, MEAN = math.sqrt(0.25 * 2.0), (2.0 - 0.25) / math.log(2.0 / 0.25)
check('lum_settings_json_serialisable', isinstance(__import__('json').dumps(st), str)
      and lum_cfg['white_balance_luminance_normalised'] is True and 'luminance-normalised' in st['white_balance']
      and 'NOT' not in st['white_balance'])
check('lum_effective_factor_equals_brightness_draws', np.allclose(eff, d['brightness'], rtol=1e-12, atol=0)
      and np.abs(w_draw - 1).max() < 1e-12, f'max |luma - 1| over 200k draws {np.abs(w_draw - 1).max():.1e}')
check('lum_settings_match_closed_form',
      eff_cfg['equals_brightness_factor'] is True and abs(eff_cfg['min'] - 0.25) < 1e-12 and abs(eff_cfg['max'] - 2.0) < 1e-12
      and abs(eff_cfg['geomean'] - GEO) < 1e-12 and abs(eff_cfg['mean'] - MEAN) < 1e-12
      and 0 <= eff_cfg['fraction_below_0.25'] < 1e-12 and 0 <= eff_cfg['fraction_above_2.0'] < 1e-12
      and lum_cfg['brightness_factor_alone'] == {'min': 0.25, 'max': 2.0, 'geomean': lum_cfg['brightness_factor_alone']['geomean'],
                                                 'mean': lum_cfg['brightness_factor_alone']['mean']}
      and abs(lum_cfg['brightness_factor_alone']['geomean'] - GEO) < 1e-12 and abs(lum_cfg['brightness_factor_alone']['mean'] - MEAN) < 1e-12
      and all(wl_cfg[f'at_{k}K'] == 1.0 for k in (3000, 5000, 6500, 8500)) and wl_cfg['max_abs_deviation_from_1'] < 1e-12
      and abs(wl_cfg['min'] - 1) < 1e-12 and abs(wl_cfg['max'] - 1) < 1e-12 and abs(wl_cfg['mean_over_T'] - 1) < 1e-12,
      f"cfg geomean {eff_cfg['geomean']:.6f} (sqrt 0.5 {GEO:.6f}) mean {eff_cfg['mean']:.6f} (1.75/ln8 {MEAN:.6f}) "
      f"below0.25 {eff_cfg['fraction_below_0.25']:.1e} above2 {eff_cfg['fraction_above_2.0']:.1e}")
check('lum_settings_match_monte_carlo',
      eff.min() >= 0.25 - 1e-12 and eff.max() <= 2.0 + 1e-12 and abs(np.exp(np.log(eff).mean()) - eff_cfg['geomean']) < 0.004
      and abs(eff.mean() - eff_cfg['mean']) < 0.005 and np.mean(eff < 0.25 - 1e-12) == 0 and np.mean(eff > 2.0 + 1e-12) == 0,
      f'draws geomean {np.exp(np.log(eff).mean()):.4f} mean {eff.mean():.4f} range [{eff.min():.4f}, {eff.max():.4f}]')
check('lum_settings_clipping_note', abs(clip_cfg['white_balance_channel_gain_max'] - hand_gain[0, 0]) < 3e-4
      and abs(clip_cfg['white_balance_channel_gain_min'] - hand_gain[0, 2]) < 3e-4
      and abs(clip_cfg['max_channel_gain'] - 2.0 * hand_gain[0, 0]) < 6e-4
      and abs(clip_cfg['never_clipped_below_pixel_value'] - 255.0 / (2.0 * hand_gain[0, 0])) < 0.05
      and 'clip' in clip_cfg['note'] and 'luminance.clipping' in st['arithmetic'],
      f"max channel gain {clip_cfg['max_channel_gain']:.4f}, unclipped below {clip_cfg['never_clipped_below_pixel_value']:.2f}")
for p in (0.0, 1.0):
    check(f'aug_fraction_applied_p{p:g}', LA(p, 1).draw(5000)['applied'].mean() == p)
check('aug_bad_p_refused', raises(LA, 1.5, 0, exc=(AssertionError,)) and raises(LA, -0.1, 0, exc=(AssertionError,)))

# Determinism and independence of p
a1, a2 = LA(0.5, 42), LA(0.5, 42)
seq1 = [a1.draw(8) for _ in range(5)]
seq2 = [a2.draw(8) for _ in range(5)]
check('aug_deterministic_by_seed', all(all(np.array_equal(x[k], y[k]) for k in x) for x, y in zip(seq1, seq2))
      and a1.summary() == a2.summary())
seq3 = [LA(0.5, 43).draw(8) for _ in range(1)]
check('aug_seed_changes_draws', not np.array_equal(seq1[0]['kelvin'], seq3[0]['kelvin']))
lo_p, hi_p = LA(0.3, 42).draw(4000), LA(0.8, 42).draw(4000)
check('aug_parameters_independent_of_p', np.array_equal(lo_p['brightness'], hi_p['brightness'])
      and np.array_equal(lo_p['kelvin'], hi_p['kelvin']) and bool(np.all(hi_p['applied'][lo_p['applied']])))


# Fake data with the REAL MTData.batch / sample_windows code
def fake_data(n_frames=40, h=4, value=None, seed=5):
    r = np.random.default_rng(seed)
    dd = types.SimpleNamespace(tasks=['ta', 'tb'], items={}, lighting_batches=0,
                               active={'ta': np.ones(18, bool), 'tb': np.r_[np.ones(9, bool), np.zeros(9, bool)]},
                               q={'state_center': np.zeros(18, np.float32), 'state_scale': np.ones(18, np.float32),
                                  'action_center': np.zeros(18, np.float32), 'action_scale': np.ones(18, np.float32)})
    for t in dd.tasks:
        for e in ('e0', 'e1'):
            img = (np.full((n_frames, 3, h, h, 3), value, np.uint8) if value is not None
                   else r.integers(0, 256, (n_frames, 3, h, h, 3), dtype=np.uint8))
            dd.items[t, e] = {'images': img, 'state': r.normal(size=(n_frames, 18)).astype(np.float32),
                              'actions': r.normal(size=(n_frames, 18)).astype(np.float32),
                              'tokens': r.integers(0, 1000, (n_frames, 8)).astype(np.int32),
                              'masks': np.ones((n_frames, 8), bool)}
    dd.ids = {'train': {t: [(t, e, i) for e in ('e0', 'e1') for i in range(n_frames - 15)] for t in dd.tasks}}
    dd.weights = np.array([0.4, 0.6])
    dd.batch = lambda ids, lighting=None: bns['batch'](dd, ids, lighting)
    dd.sample_windows = lambda rng, n: bns['sample_windows'](dd, rng, n)
    return dd


def raw_images(dd, ids):
    return np.stack([dd.items[t, e]['images'][i] for t, e, i in ids])


def u8(ob):
    return np.stack([np.rint((ob.images[k].astype(np.float64) + 1) / 2 * 255) for k in KEYS], axis=1).astype(np.uint8)


def same_obs(x, y):
    return (all(np.array_equal(x[0].images[k], y[0].images[k]) for k in KEYS) and np.array_equal(x[1], y[1])
            and np.array_equal(x[0].state, y[0].state) and np.array_equal(x[0].tokenized_prompt, y[0].tokenized_prompt)
            and np.array_equal(x[0].tokenized_prompt_mask, y[0].tokenized_prompt_mask))


dd = fake_data(h=16)
ids = [('ta', 'e0', 3), ('tb', 'e1', 7), ('ta', 'e1', 20), ('tb', 'e0', 0)] * 2
before = {k: v['images'].copy() for k, v in dd.items.items()}
clean = dd.batch(ids)
off_none = dd.batch(ids, None)
off_p0 = dd.batch(ids, LA(0.0, 42).draw(len(ids)))
check('aug_off_clean_images_equal_raw', np.array_equal(u8(clean[0]), raw_images(dd, ids)))
check('aug_off_none_byte_identical', same_obs(clean, off_none))
check('aug_off_p0_byte_identical', same_obs(clean, off_p0) and dd.lighting_batches == 1)
draw_hi = LA(1.0, 7).draw(len(ids))
on = dd.batch(ids, draw_hi)
check('aug_on_non_image_fields_identical', np.array_equal(on[1], clean[1]) and np.array_equal(on[0].state, clean[0].state)
      and np.array_equal(on[0].tokenized_prompt, clean[0].tokenized_prompt)
      and np.array_equal(on[0].tokenized_prompt_mask, clean[0].tokenized_prompt_mask))
expect = np.rint(np.clip(raw_images(dd, ids).astype(np.float32) * draw_hi['gains'].astype(np.float32)[:, None, None, None, :],
                         0, 255)).astype(np.uint8)
check('aug_on_images_exact_formula', np.array_equal(u8(on[0]), expect))
check('aug_source_frames_untouched', all(np.array_equal(before[k], v['images']) for k, v in dd.items.items()))
mixed = LA(0.5, 11).draw(len(ids))
mx = u8(dd.batch(ids, mixed)[0])
rw = raw_images(dd, ids)
check('aug_unapplied_rows_byte_identical', 0 < mixed['applied'].sum() < len(ids)
      and all(np.array_equal(mx[j], rw[j]) for j in np.flatnonzero(~mixed['applied']))
      and all(not np.array_equal(mx[j], rw[j]) for j in np.flatnonzero(mixed['applied'])), str(mixed['applied'].astype(int)))
clip = apply(np.array([[[[[250, 0, 128]]]] * 3], np.uint8),
             {'applied': np.array([True]), 'gains': np.array([[2.0, 2.0, 0.5]])})
check('aug_clip_and_round', clip.dtype == np.uint8 and clip[0, :, 0, 0].tolist() == [[255, 0, 64]] * 3)

# Statistics on constant grey images. Value 90: the luminance-normalised gains reach 2 x 1.318 = 2.64 per channel
# (R at 3000 K), so 90 x 2.64 = 237 < 255 never clips (asserted here); rounding error <= 0.5 / 90 per channel gain.
GREY = 90
check('aug_stats_grey_never_clips', GREY * 2.0 * g_grid.max() < 254.5 and GREY * 2.0 * hand_gain.max() < 254.5,
      f'{GREY} x {2.0 * g_grid.max():.4f} = {GREY * 2.0 * g_grid.max():.1f}')
grey = fake_data(n_frames=40, h=2, value=GREY)
aug = LA(0.5, 2026)
meas = []
for step in range(500):
    ids_s = grey.sample_windows(np.random.default_rng(step), 8)
    dr = aug.draw(8)
    img = u8(grey.batch(ids_s, dr)[0]).astype(np.float64) / GREY              # [8, 3 cams, 2, 2, 3]
    for j in range(8):
        meas.append((dr['applied'][j], img[j].reshape(3, -1, 3), dr['brightness'][j], dr['kelvin'][j]))
app = [m for m in meas if m[0]]
changed = np.mean([not np.allclose(m[1], 1.0) for m in meas])
g_meas = np.array([m[1][0, 0] for m in app])                                    # measured RGB gain, camera 0
same_cams = all(np.array_equal(m[1][c], m[1][0]) for m in meas for c in (1, 2))
same_px = all(np.all(m[1] == m[1][:, :1]) for m in meas)
k_app = np.array([m[3] for m in app])
b_app = np.array([m[2] for m in app])
check('aug_stats_fraction_changed', abs(changed - 0.5) < 0.04 and abs(len(app) / len(meas) - 0.5) < 0.04, f'{changed:.3f} of {len(meas)}')
check('aug_stats_one_gain_for_all_cameras_and_pixels', same_cams and same_px)
check('aug_stats_measured_gain_matches_draw', np.allclose(g_meas, b_app[:, None] * wb(k_app), rtol=0, atol=0.5 / GREY + 1e-6))
# Channel ratios carry the colour temperature only (brightness cancels): B/R follows the Kelvin model (rows whose
# channels are all >= 50 after the change, so rounding is <= 1 % per channel) and ranks like T
bright = g_meas.min(1) * GREY >= 50
br = g_meas[bright, 2] / g_meas[bright, 0]


def ranks(x):
    return np.argsort(np.argsort(x))


spearman = float(np.corrcoef(ranks(br), ranks(k_app[bright]))[0, 1])
check('aug_stats_channel_ratio_follows_kelvin', bright.sum() > 300
      and np.allclose(br, wb(k_app[bright])[:, 2] / wb(k_app[bright])[:, 0], rtol=0.021, atol=0) and spearman > 0.99,
      f'n={bright.sum()} spearman(B/R, T) {spearman:.4f}')
# Brightness statistics from the images: G gain / wb_G(T) = brightness; log-uniform on [0.25, 2] (mean log, range)
b_meas = g_meas[:, 1] / wb(k_app)[:, 1]
check('aug_stats_brightness_from_images', abs(np.log(b_meas).mean() - (lo + hi) / 2) < 4 * (hi - lo) / math.sqrt(12 * len(b_meas))
      and b_meas.min() > 0.24 and b_meas.max() < 2.03, f'geomean {np.exp(np.log(b_meas).mean()):.3f} n={len(b_meas)}')
# Luminance from the images: the Rec. 601 luma of the measured per-channel gain is the drawn brightness, row by row
# (whatever T), within the rounding of one channel (0.5 / GREY); hence log-uniform like the brightness itself
lum = luma601(g_meas)
check('aug_stats_luminance_equals_brightness', np.allclose(lum, b_app, rtol=0, atol=0.5 / GREY + 1e-6)
      and abs(lum.mean() - b_app.mean()) < 0.002
      and abs(np.log(lum).mean() - (lo + hi) / 2) < 4 * (hi - lo) / math.sqrt(12 * len(lum)),
      f'max |luma - brightness| {np.abs(lum - b_app).max():.4f}, mean {lum.mean():.4f} vs {b_app.mean():.4f}, '
      f'geomean {np.exp(np.log(lum).mean()):.4f}')
s = aug.summary()
check('aug_summary', s['samples'] == 4000 and s['applied'] == len(app) and abs(s['fraction_applied'] - len(app) / 4000) < 1e-12
      and 0.25 <= s['brightness_min'] <= s['brightness_max'] <= 2.0 and 3000 <= s['kelvin_min'] <= s['kelvin_max'] <= 8500)
check('aug_tensorboard_scalars', set(L['lighting_tb'](s)) == {f'lighting_aug/{k}' for k in (
    'p', 'fraction_applied', 'brightness_min', 'brightness_max', 'brightness_geomean', 'kelvin_min', 'kelvin_max', 'kelvin_mean')})
empty = LA(0.0, 1)
empty.draw(8)
check('aug_summary_none_applied', empty.summary()['applied'] == 0 and empty.summary()['brightness_min'] is None
      and set(L['lighting_tb'](empty.summary())) and empty.summary()['fraction_applied'] == 0.0)

# Determinism of whole augmented batches; the window sampler stream does not depend on the augmentation
b1 = [fake_data(h=8).batch(ids, LA(0.5, 42).draw(len(ids))) for _ in range(2)]
check('aug_batches_deterministic_by_seed', same_obs(b1[0], b1[1]))
w_plain, w_aug = fake_data(), fake_data()
rng_a, rng_b, la = np.random.default_rng(42), np.random.default_rng(42), LA(0.5, 42)
seq_a, seq_b = [], []
for _ in range(20):
    seq_a.append(w_plain.sample_windows(rng_a, 8))
    ids_b = w_aug.sample_windows(rng_b, 8)
    w_aug.batch(ids_b, la.draw(8))
    seq_b.append(ids_b)
check('aug_does_not_change_sampled_windows', seq_a == seq_b)

# lighting_batch_check (used by the GPU preflight on real images) passes on the real code and catches bugs
nat = fake_data(h=64, seed=9)
nat_ids = [('ta', 'e0', 1), ('tb', 'e1', 2), ('ta', 'e1', 3), ('tb', 'e0', 4)] * 2
for t, e in nat.items:                                        # smooth natural-ish images with values in 8..120 mostly
    yy, xx = np.mgrid[0:64, 0:64]
    nat.items[t, e]['images'][:] = (20 + (yy + xx) % 90)[None, None, :, :, None].astype(np.uint8)
clean_nat = nat.batch(nat_ids)
good = L['lighting_batch_check'](nat, nat_ids, clean_nat, LA(1.0, 43).draw(8))
mixed_nat = L['lighting_batch_check'](nat, nat_ids, clean_nat, LA(0.5, 3).draw(8))
check('batch_check_ok_forced', good['ok'] and good['applied_rows'] == 8, str([r['max_rel_err'] for r in good['rows']])[:120])
check('batch_check_ok_mixed', mixed_nat['ok'] and 0 < mixed_nat['applied_rows'] < 8)
# the extreme draw (brightness 2, 3000 K: R gain 2.64) on images spanning the whole measured range 8..120 clips every
# R value above 96; the check must measure on the unclipped pixels only and still pass (counting the clipped ones
# biases the R ratio by -2.3 %, beyond the 2 % tolerance: the check without the clip exclusion fails here)
ext_nat = fake_data(h=64, seed=9)
for t, e in ext_nat.items:
    yy, xx = np.mgrid[0:64, 0:64]
    ext_nat.items[t, e]['images'][:] = (8 + (yy + xx) % 113)[None, None, :, :, None].astype(np.uint8)
ext_draw = {'applied': np.ones(8, bool), 'brightness': np.full(8, 2.0), 'kelvin': np.full(8, 3000.0),
            'gains': 2.0 * wb(np.full(8, 3000.0))}
ext = L['lighting_batch_check'](ext_nat, nat_ids, ext_nat.batch(nat_ids), ext_draw)
check('batch_check_ok_extreme_gain_with_clipping', ext['ok'] and ext['applied_rows'] == 8
      and all(r['measured_channels'] == 9 for r in ext['rows']) and 120 * ext_draw['gains'][0, 0] > 255,
      f"max rel err {max(r['max_rel_err'] for r in ext['rows']):.4f}")
bad_draw = LA(1.0, 43).draw(8)
bad_nat = fake_data(h=64, seed=9)
bad_nat.items = nat.items


def wrong_gain_batch(ids, lighting=None):          # bug: one row gets another row's gains
    if lighting is not None:
        lighting = {**lighting, 'gains': np.roll(lighting['gains'], 1, axis=0)}
    return bns['batch'](bad_nat, ids, lighting)


bad_nat.batch = wrong_gain_batch
check('batch_check_detects_wrong_row_gain', not L['lighting_batch_check'](bad_nat, nat_ids, clean_nat, bad_draw)['ok'])


def state_leak_batch(ids, lighting=None):           # bug: augmentation touches a non-image field
    ob, ac = bns['batch'](nat, ids, lighting)
    if lighting is not None:
        ob.state = ob.state + 1e-3
    return ob, ac


leak = types.SimpleNamespace(**{**vars(nat), 'batch': state_leak_batch})
check('batch_check_detects_non_image_change', not L['lighting_batch_check'](leak, nat_ids, clean_nat, LA(1.0, 43).draw(8))['ok'])

# ============================================================================================ eval path never augmented
# (1) static: every `.batch(` call of train_mt.py; only the two training-step calls and the forced check pass `lighting`.
parents = {}
for node in ast.walk(TREE):
    for child in ast.iter_child_nodes(node):
        parents[child] = node


def where(node):
    """(innermost function, loops between the call and that function)."""
    funcs, loops = [], []
    while node in parents:
        node = parents[node]
        if isinstance(node, ast.FunctionDef):
            funcs.append(node.name)
        elif isinstance(node, (ast.While, ast.For)) and not funcs:
            loops.append(type(node).__name__)
    return funcs[0], tuple(loops)


calls = [(where(n), [k.arg for k in n.keywords], len(n.args)) for n in ast.walk(TREE)
         if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'batch'
         and not (isinstance(n.func.value, ast.Name) and n.func.value.id == 'RecipeData')]
with_light = sorted((c[0], c[1], c[2]) for c in calls if 'lighting' in c[1])
check('static_lighting_only_in_training_steps', with_light == sorted([
    (('_main', ('While',)), ['lighting'], 1), (('preflight', ('For',)), ['lighting'], 1),
    (('lighting_batch_check', ()), ['lighting'], 1)]), str(with_light))
others = [c for c in calls if 'lighting' not in c[1]]
check('static_other_batch_calls_have_no_lighting', all(c[2] == 1 and not c[1] for c in others)
      and sorted(c[0][0] for c in others) == ['evaluate', 'mask_routing_test', 'preflight', 'recipe_a_parity'],
      str(sorted(c[0] for c in others)))
# (2) dynamic: the real evaluate() of _main on the real batch() code: no call carries lighting, every observation the
# sampler sees holds the raw frames, and the augmented-batch counter stays 0.
fn = next(n for n in ast.walk(TREE) if isinstance(n, ast.FunctionDef) and n.name == '_main')
ev = next(n for n in fn.body if isinstance(n, ast.FunctionDef) and n.name == 'evaluate')
evd = fake_data(n_frames=60, h=4)
evd.split = {t: {'validation': ['e0', 'e1']} for t in evd.tasks}
evd.action_mean = {t: np.zeros(18, np.float32) for t in evd.tasks}
evd.metric_norm = {t: {} for t in evd.tasks}
seen = []


def spy_batch(ids, *a, **kw):
    seen.append((list(ids), a, kw))
    return bns['batch'](evd, ids, *a, **kw)


evd.batch = spy_batch
evd.eval_windows = lambda per: [(t, e, int(i)) for t in evd.tasks for e in evd.split[t]['validation']
                                for i in np.linspace(0, 60 - 16, per, dtype=int)]
evns = {'np': np, 'time': __import__('time'), 'EVAL_BATCH': 8, 'DIMS': 18, 'HORIZON': 16,
        'SUMMARY_KEYS': ['normalized_active_mse', 'active_joint_rmse_rad', 'gripper_mae_mm'], 'data': evd, 'ds': None,
        'metrics': lambda p, a, s, n: {'normalized_active_mse': 0.0, 'active_joint_rmse_rad': 0.0, 'gripper_mae': 0.0},
        'jax': types.SimpleNamespace(random=types.SimpleNamespace(key=lambda k: k), device_put=lambda x, d: x)}
exec(compile(ast.Module([ev], []), 'train_mt.py', 'exec'), evns)
images_raw = []


def sampler(params, key, observation):
    images_raw.append(np.array_equal(u8(observation), raw_images(evd, seen[-1][0])))
    return np.zeros((8, 16, 32), np.float32)


evns['evaluate'](sampler, None, evd.eval_windows(16))
check('eval_never_augmented', len(seen) == 8 and all(not a and not kw for _, a, kw in seen) and evd.lighting_batches == 0
      and all(images_raw) and len(images_raw) == 8, f'{len(seen)} eval batches')

# ============================================================================== preflight prompt audit (batch_table)
# The real batch_table of train_mt.py with a stand-in tokenizer that is openpi's PaligemmaTokenizer.tokenize (pi0.5
# format, same cleaning, BOS, False padding) on the real PaliGemma sentencepiece model: the audit records the WHOLE
# decoded task text, so task1-2 and task1-3 (same official text, different suffix) are told apart in the report.
try:
    import sentencepiece

    class FakeTok:
        def __init__(self, max_len=128):
            self._tokenizer = sentencepiece.SentencePieceProcessor(model_proto=TOKENIZER.read_bytes())
            self.max_len = max_len

        def tokenize(self, prompt, state):
            cleaned = prompt.strip().replace('_', ' ').replace('\n', ' ')
            disc = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
            tokens = self._tokenizer.encode(f'Task: {cleaned}, State: {" ".join(map(str, disc))};\nAction: ', add_bos=True)
            n = len(tokens)
            return np.asarray(tokens + [False] * (self.max_len - n)), np.asarray([True] * n + [False] * (self.max_len - n))

    ftok = FakeTok()
    T = extract({'decoded_task_text', 'expected_task_text', 'batch_table', 'DIM_NAMES'},
                {'mt_prompt': P, 'DIMS': 18, 'HORIZON': 16})
    # every official prompt: decode(encode(pi0.5 string)) before ', State:' == 'Task: ' + prompt, ends with its suffix
    rt = {}
    for v in EXPECTED:
        toks, msk = ftok.tokenize(P.training_prompt(v), np.linspace(-1, 1, 18))
        text = T['decoded_task_text'](ftok._tokenizer.decode(toks[msk].tolist()))
        rt[v] = text == T['expected_task_text'](P.training_prompt(v)) == 'Task: ' + EXPECTED[v] and text.endswith(P.layer_suffix(v))
    check('audit_decoded_task_text_roundtrip_all_ten', all(rt.values()), str([v for v, ok in rt.items() if not ok]))
    two = ['task1-2_tower_transfer_2', 'task1-3_tower_transfer_3']
    r5 = np.random.default_rng(5)
    ad = types.SimpleNamespace(tasks=two, prompts={t: P.training_prompt(t) for t in two}, items={},
                               active={two[0]: np.ones(18, bool), two[1]: np.r_[np.ones(9, bool), np.zeros(9, bool)]},
                               q={'state_center': np.zeros(18, np.float32), 'state_scale': np.ones(18, np.float32),
                                  'action_center': np.zeros(18, np.float32), 'action_scale': np.ones(18, np.float32)},
                               lighting_batches=0)
    for t in two:
        st18 = np.clip(r5.normal(scale=0.5, size=(30, 18)), -1, 1).astype(np.float32)
        tk, mk = zip(*(ftok.tokenize(ad.prompts[t], s) for s in st18))
        ad.items[t, 'e0'] = {'images': np.zeros((30, 3, 2, 2, 3), np.uint8), 'state': st18,
                             'actions': r5.normal(size=(30, 18)).astype(np.float32),
                             'tokens': np.array(tk, np.int32), 'masks': np.array(mk, bool)}
    a_ids = [(two[0], 'e0', 2), (two[1], 'e0', 5), (two[0], 'e0', 9), (two[1], 'e0', 11)]
    a_ob, a_ac = bns['batch'](ad, a_ids)
    a_rows = T['batch_table'](ad, ftok, a_ids, a_ob, a_ac)
    check('audit_rows_record_full_task_text', all(
        r['decoded_prompt_task'] == 'Task: ' + ad.prompts[r['task']] and r['decoded_task_equals_prompt']
        and r['decoded_ends_with_layer_suffix'] and r['tokens_equal_own_prompt'] and r['tokens_differ_from_every_other_prompt']
        and 'decoded_prompt_head' not in r for r in a_rows)
          and a_rows[0]['decoded_prompt_task'] != a_rows[1]['decoded_prompt_task'],
          ' | '.join(r['decoded_prompt_task'][-40:] for r in a_rows[:2]))
    # routing bug: every row carries the tokens of the other layer variant (rows 0<->1, 2<->3 swapped)
    perm = [1, 0, 3, 2]
    bad_ob = FakeObservation(**{**vars(a_ob), 'tokenized_prompt': a_ob.tokenized_prompt[perm],
                                'tokenized_prompt_mask': a_ob.tokenized_prompt_mask[perm]})
    s_rows = T['batch_table'](ad, ftok, a_ids, bad_ob, a_ac)
    check('audit_detects_wrong_layer_suffix', not any(r['decoded_task_equals_prompt'] or r['decoded_ends_with_layer_suffix']
                                                      or r['tokens_equal_own_prompt'] for r in s_rows),
          ' | '.join(r['decoded_prompt_task'][-22:] for r in s_rows[:2]))
except ImportError as exc:
    check('audit_decoded_task_text_roundtrip_all_ten', False, f'sentencepiece missing: {exc}')

print('UNIT_TESTS_PROMPT_AUG', 'passed' if all(results.values()) else 'FAILED', sum(results.values()), '/', len(results), flush=True)
sys.exit(0 if all(results.values()) else 1)
