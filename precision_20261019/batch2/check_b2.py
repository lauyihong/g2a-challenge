"""Batch-2 CPU checks (2026-10-20). No GPU (JAX_PLATFORMS=cpu), no download; writes only under batch2/.

usage (training root, openpi venv): run_b2.sh cpu-check [main|tiny]
  main  census decision + E4-PC files; pinned code; first-batch parity (batches built by the trainers' own code,
        extracted verbatim from comparison_pi05_v3.main / train_aux.main and fed with each variant's data object and the
        arguments parsed by the trainer's own parser): auxe6 == the E6 run's batches, auxr07 == E1's, e1twin / e6s43
        paired (same windows; differences only in the back-arm columns 8:15); AUX label checks on the relabelled data;
        argument parity through each trainer's own facility (train_aux --aux-compare-run dry runs up to the model build,
        comparison_pi05_v3 parse + the batch-2 config hook against E1's config.json), with negative controls.
  tiny  train_aux.py end to end through train_b2.py --cpu-tiny-test (AUX_TINY_TEST=1 dummy model, real data, 2 steps)
        for auxe6 and auxr07: config.json blocks, beta, control resolution, aux_start batch2_ratio, complete.json.
Writes batch2/results/check_b2_<group>.json; exit 1 if any check fails. Scratch: batch2/scratch/check_<group>_<utc>/.
"""
import os
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.pop('AUX_TINY_TEST', None)
import ast
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys
import textwrap
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_b2 as T  # noqa: E402

RESULTS = {}
TS = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
DL = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat(timespec='seconds')


def check(name, ok, **info):
    RESULTS[name] = {'ok': bool(ok), **info}
    print(('PASS ' if ok else 'FAIL ') + name, json.dumps(info, default=str)[:1500], flush=True)


def guarded(name, fn):
    try:
        fn()
    except Exception as error:  # noqa: BLE001
        check(f'{name}: no exception', False, error=repr(error)[:2000], traceback=traceback.format_exc()[-3000:])


# ------------------------------------------------------------------ trainer code, verbatim
WANT = {'active', 'tok', 'noise_rng', 'n_of', 'phase', 'train_ids', 'padded_ids', 'is_transition', 'weights', 'np_rng',
        'batcher', 'make_batch'}
FUNCS = {'frame', 'window', 'padded_actions', 'make_batch'}


def _names(t):
    if isinstance(t, ast.Name):
        return {t.id}
    if isinstance(t, (ast.Tuple, ast.List)):
        return set().union(*(_names(x) for x in t.elts))
    return set()


def batch_program(module, label):
    """The batch construction + sampler statements of module.main(), copied verbatim from its source (same order), run
    as a function of (args, data, n_steps) in the module's globals. Returns (function, source)."""
    path = Path(module.__file__)
    src = path.read_text()
    main = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'main']
    assert len(main) == 1
    keep = []
    for st in main[0].body:
        if isinstance(st, ast.FunctionDef) and st.name in FUNCS:
            keep.append(st)
        elif isinstance(st, ast.Assign) and set().union(*(_names(t) for t in st.targets)) & WANT:
            keep.append(st)
        elif isinstance(st, ast.If) and isinstance(st.test, ast.Name) and st.test.id == 'padded_ids':
            keep.append(st)
    loops = [st for st in main[0].body if isinstance(st, ast.While)]
    assert len(loops) == 1
    ids_st = [s for s in loops[0].body if isinstance(s, ast.Assign) and set().union(*(_names(t) for t in s.targets)) == {'ids'}]
    assert len(ids_st) == 1

    def seg(node, ind):
        return textwrap.indent(textwrap.dedent(ast.get_source_segment(src, node, padded=True)), ' ' * ind)
    code = ('def _program(args, data, n_steps):\n' + '\n'.join(seg(s, 4) for s in keep) +
            '\n    _out = []\n    for _k in range(n_steps):\n' + seg(ids_st[0], 8) +
            '\n        _out.append((ids, make_batch(ids, train=True)))\n'
            '    return {"batches": _out, "train_ids": train_ids, "is_transition": is_transition, "weights": weights}\n')
    ns = dict(vars(module))
    exec(compile(code, f'<{label}: batch program from {path.name}>', 'exec'), ns)  # noqa: S102
    return ns['_program'], code


def leaves(batch):
    import jax
    import numpy as np
    ob, ac = batch
    flat, tree = jax.tree_util.tree_flatten(ob)
    return [np.asarray(x) for x in flat] + [np.asarray(ac)], tree


def same_batches(r1, r2):
    import numpy as np
    out = []
    for (ids1, b1), (ids2, b2) in zip(r1['batches'], r2['batches']):
        l1, t1 = leaves(b1)
        l2, t2 = leaves(b2)
        out.append(bool(ids1 == ids2 and t1 == t2 and len(l1) == len(l2) and
                        all(x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y) for x, y in zip(l1, l2))))
    return out


def ids_json(ids):
    return [[e[-8:], int(i)] for e, i in ids]


# ------------------------------------------------------------------ main group
def group_main():
    import numpy as np
    E6M = T.import_e6()
    TA = T.import_ta()
    v3 = E6M.v3
    AC = TA.AC
    C = T.C
    scratch = HERE / 'scratch' / f'check_main_{TS}'
    scratch.mkdir(parents=True, exist_ok=False)
    e1_config = json.loads((C / 'runs' / T.E1_NAME / 'config.json').read_text())
    e6_config = json.loads((C / 'runs' / T.E6_NAME / 'config.json').read_text())
    aux_ref_config = json.loads((C / 'runs' / T.AUX_REF / 'config.json').read_text())
    progress = {r: [json.loads(x) for x in (C / 'runs' / r / 'progress.jsonl').read_text().splitlines()[:2]] for r in (T.E1_NAME, T.E6_NAME)}

    # ---- census / E4-PC / pins / reference runs
    dec = T.census_decision()
    check('census: pre-registered rule applied from census_report.json (sha pinned)',
          dec['train_E4_PC'] is False and dec['E1_camera_share_approach'] > dec['E1_camera_share_place'],
          decision=dec, fourth_card='e6s43 (E6, data seed 43)')
    e4 = {n: (T.ATT_DIR / n) for n in ('run_e4pc.sh', 'train_e4pc.py', 'check_preflight_e4pc.py', 'pc_windows.py')}
    gated = 'train_E4_PC' in (T.ATT_DIR / 'run_e4pc.sh').read_text() and 'E4PC_CENSUS_OVERRIDE' in (T.ATT_DIR / 'run_e4pc.sh').read_text()
    check('E4-PC code exists (not used: the census rejects it; run_e4pc.sh itself refuses without an override)',
          all(p.exists() and p.stat().st_size > 1000 for p in e4.values()) and gated,
          files={n: {'bytes': p.stat().st_size, 'sha256': T.sha256(p)[:16]} for n, p in e4.items()})
    check('pinned code and data unchanged (trainers, labels, relabel manifest)', T.verify_pinned(), pinned=list(T.PINNED))
    check('E1 keys of train_e6 == CONTROL_KEYS of train_aux (same recipe key list)', list(E6M.E1_KEYS) == list(TA.CONTROL_KEYS))
    check('E6 run config == E1 config on every recipe key (so auxe6 vs E6 is also vs E1)',
          all(e6_config[k] == e1_config[k] for k in list(TA.CONTROL_KEYS) + ['protocol_sha', 'tokenizer_sha256', 'train_windows', 'transition_windows']))
    check('E6 run used prepared_relabel_v6 (manifest sha pinned) with validation_eval and E1 normalization',
          e6_config['e6']['dataset_manifest_sha256'] == T.RELABEL_MANIFEST_SHA256 and e6_config['e6']['val_labels'] == 'relabeled'
          and e6_config['e6']['pinned_normalization_sha256'] == E6M.E1_NORM_SHA256
          and T.sha256(C / 'prepared_relabel_v6/relabel_summary.json') == e6_config['e6']['relabel_summary_sha256'])
    a = aux_ref_config['aux_src']
    check('AUX reference run: beta auto at ratio 0.35 -> beta == AUX_REF_BETA; auxr07 beta = exactly 2x',
          aux_ref_config['aux_beta'] == 'auto' and a['ratio_target'] == 0.35 and a['beta'] == T.AUX_REF_BETA
          and abs(a['calibration']['realized_ratio'] - 0.35) < 1e-9 and T.VARIANTS['auxr07']['beta'] == 2 * T.AUX_REF_BETA,
          reference_beta=a['beta'], auxr07_beta=T.VARIANTS['auxr07']['beta'], reference_calibration=a['calibration'])

    # ---- data objects (each variant's own, plus the E6-run and E1 references)
    t0 = time.time()
    data = {v: T.make_data(v, E6M=E6M, TA=TA) for v in T.VARIANTS}
    ref_e6 = E6M.RelabelData(validation_root=E6M.RELABEL / 'validation_eval')   # train_e6.main(val_labels='relabeled')
    ref_e1 = E6M.RelabelData(train_root=E6M.ORIGINAL, validation_root=E6M.ORIGINAL)   # e1ref: bit-identical to E1 (10-19 preflight)
    check('data objects built (train + validation only)', all(set(d.ids) == {'train', 'validation'} for d in list(data.values()) + [ref_e6, ref_e1]),
          seconds=round(time.time() - t0), roots={v: {k: str(r) for k, r in getattr(d, 'roots', {'train': 'comparison/prepared (TrainValData)'}).items()} for v, d in data.items()})
    e1q = dict(np.load(C / 'runs' / T.E1_NAME / 'pi_normalization.npz'))
    check('every variant uses E1 normalization bit for bit',
          all(all(np.array_equal(d.q[k], e1q[k]) for k in e1q) for d in data.values()))

    # ---- arguments as each trainer's own parser sees them
    parsed = {}
    for v in T.VARIANTS:
        try:
            T.run(v, T.VARIANTS[v]['name'], DL, runs_root=scratch / f'parse_{v}', data=data[v], dry='parse')
        except T.DryStop as stop:
            parsed[v] = stop.args[0]
    saved = v3.argparse
    v3.argparse = T._parse_shim(saved)
    sys.argv = ['comparison_pi05_v3.py', '--name', 'reference_e1_recipe', '--deadline-utc', DL] + list(E6M.E1_RECIPE)
    try:
        v3.main()
    except T.DryStop as stop:
        parsed['E1/E6 recipe'] = stop.args[0]
    finally:
        v3.argparse = saved
    check('trainer argument parse (dry) for all variants and the E1/E6 reference', set(parsed) == set(T.VARIANTS) | {'E1/E6 recipe'},
          seeds={k: vars(n)['seed'] for k, n in parsed.items()})

    # ---- first-batch parity, batches from the trainers' own code
    prog_v3, src_v3 = batch_program(v3, 'comparison_pi05_v3')
    prog_ta, src_ta = batch_program(TA, 'train_aux')
    (scratch / 'batch_program_v3.py').write_text(src_v3)
    (scratch / 'batch_program_train_aux.py').write_text(src_ta)
    n = 5
    r_e6 = prog_v3(parsed['E1/E6 recipe'], ref_e6, n)        # the E6 run's first batches
    r_e1 = prog_v3(parsed['E1/E6 recipe'], ref_e1, n)        # E1's first batches
    r_auxe6 = prog_ta(parsed['auxe6'], data['auxe6'], n)
    r_auxr07 = prog_ta(parsed['auxr07'], data['auxr07'], n)
    r_e1twin = prog_v3(parsed['e1twin'], data['e1twin'], 20)
    r_e6s43 = prog_v3(parsed['e6s43'], data['e6s43'], 20)
    eq = same_batches(r_auxe6, r_e6)
    check('FIRST BATCH auxe6 == the E6 run (ids, images, state, tokens, masks, actions bit-identical; steps 1-5)', all(eq),
          per_step=eq, step1_ids=ids_json(r_auxe6['batches'][0][0]), train_windows=len(r_auxe6['train_ids']))
    eq = same_batches(r_auxr07, r_e1)
    check('FIRST BATCH auxr07 == E1 (bit-identical; steps 1-5)', all(eq), per_step=eq, step1_ids=ids_json(r_auxr07['batches'][0][0]))
    check('E6 run and E1 drew the same windows at seed 42 (pairing)',
          [b[0] for b in r_e6['batches']] == [b[0] for b in r_e1['batches']])
    first42 = set(r_e1['batches'][0][0])
    first43 = r_e1twin['batches'][0][0]
    check('e1twin: data seed 43 draws a different stream on E1 data (E1 data object == e1ref)',
          first43 != r_e1['batches'][0][0] and len(r_e1twin['train_ids']) == len(r_e1['train_ids']) == e1_config['train_windows']
          and int(r_e1twin['is_transition'].sum()) == e1_config['transition_windows'],
          step1_ids_seed43=ids_json(first43), overlap_with_seed42_step1=len(first42 & set(first43)))
    # e6s43 vs e1twin: same windows, differences confined to the back arm (state/actions columns 8:15)
    same_ids, img_eq, tok_diff, st_cols, ac_cols, changed = True, True, 0, set(), set(), 0
    for (i1, (o1, a1)), (i2, (o2, a2)) in zip(r_e6s43['batches'], r_e1twin['batches']):
        same_ids &= i1 == i2
        img_eq &= all(np.array_equal(np.asarray(o1.images[k]), np.asarray(o2.images[k])) for k in o1.images)
        s1, s2 = np.asarray(o1.state), np.asarray(o2.state)
        st_cols |= set(np.nonzero((s1 != s2).any(0))[0].tolist())
        x1, x2 = np.asarray(a1), np.asarray(a2)
        ac_cols |= set(np.nonzero((x1 != x2).any((0, 1)))[0].tolist())
        changed += int((x1 != x2).any((1, 2)).sum())
        tok_diff += int((np.asarray(o1.tokenized_prompt) != np.asarray(o2.tokenized_prompt)).any(1).sum())
    check('e6s43 vs e1twin paired: same 160 windows (20 steps), identical images; state/action differences only in back-arm '
          'columns 8:15', same_ids and img_eq and st_cols <= set(range(8, 15)) and ac_cols <= set(range(8, 15)) and changed > 0,
          state_cols=sorted(st_cols), action_cols=sorted(ac_cols), windows_with_relabelled_actions=changed, windows_with_token_change=tok_diff)

    # ---- AUX labels on the relabelled data (auxe6)
    labels, meta = AC.load_labels()      # asserts the npz sha against its metadata
    lab_sha = AC.sha256(AC.LABELS)
    check('AUX labels file unchanged: sha == label metadata == AUX reference run config == pinned',
          lab_sha == meta['outputs'][AC.LABELS.name] == aux_ref_config['aux_src']['labels_sha256'] == T.PINNED['evaluation/precision_20261019/aux/labels/aux_src_labels_v2.npz'],
          sha256=lab_sha, test_split_opened=meta['test_split_opened'])
    test = set(E6M.TEST)
    check('AUX labels: train/validation episodes only, none of the test split',
          set(labels['split'].tolist()) <= {'train', 'validation'} and not (set(labels['episode'].tolist()) & test),
          rows={s: int((labels['split'] == s).sum()) for s in ('train', 'validation')})
    ids_all = list(zip(labels['episode'].tolist(), labels['frame'].tolist()))
    d6 = data['auxe6']
    st_changed = [(e, i) for e, i in ids_all if not np.array_equal(d6.items[e]['state'][i], ref_e1.items[e]['state'][i])]
    imgs_linked = all(os.path.realpath(d6.roots['train' if e in set(d6.protocol['split']['train']) else 'validation'] / e / 'images.npy')
                      == os.path.realpath(C / 'prepared' / e / 'images.npy') for e in sorted(set(labels['episode'].tolist())))
    check('relabelling leaves every AUX-labelled frame\'s state untouched and the images are the original files',
          not st_changed and imgs_linked, labelled_frames=len(ids_all), state_rows_changed=len(st_changed))
    b6 = TA.Batcher(d6, 'events', 'recorded', 0.0, 42, 0)
    bo = TA.Batcher(data['auxr07'], 'events', 'recorded', 0.0, 42, 0)
    s20 = np.concatenate([b6.state20(ids_all[k:k + 256]) for k in range(0, len(ids_all), 256)])
    check('state20 (trainer state input) on ALL labelled frames under the relabelled data == label file state20',
          np.array_equal(s20, labels['state20']), rows=len(ids_all))
    ok_obs = True
    for k in range(0, len(ids_all), 64):
        part = ids_all[k:k + 64]
        l1, t1 = leaves(b6(part, train=False))
        l2, t2 = leaves(bo(part, train=False))
        ok_obs &= t1 == t2 and all(np.array_equal(x, y) for x, y in zip(l1[:-1], l2[:-1]))   # observation leaves (not actions)
    check('AUX head inputs (observations) on all labelled frames: relabelled data == original data (bit-identical)', ok_obs, rows=len(ids_all))
    act_changed = sum(not np.array_equal(np.asarray(d6.items[e]['actions'][i:i + 16]), np.asarray(ref_e1.items[e]['actions'][i:i + 16])) for e, i in ids_all)
    check('info: labelled frames whose 16-step action window is relabelled (only the action loss sees these; aux uses ob only)',
          True, rows_with_changed_action_window=int(act_changed), rows=len(ids_all))
    lab = TA.labelled_sets(d6, b6, labels)
    check('train_aux.labelled_sets on the relabelled data passes (its own window-start and state20 probes)',
          {s: len(lab[s]['ids']) for s in lab} == {s: int((labels['split'] == s).sum()) for s in ('train', 'validation')},
          labelled={s: len(lab[s]['ids']) for s in lab})

    # ---- argument parity through the trainers' own compare facilities
    def dry_compare(tag, variant, extra=()):
        try:
            T.run(variant, T.VARIANTS[variant]['name'], DL, runs_root=scratch / f'compare_{tag}', data=data[variant], dry='compare', extra_argv=extra)
        except T.DryStop as stop:
            return 'DRY_STOP', str(stop.args[0])
        except AssertionError as error:
            return 'ASSERT', str(error)[:400]
        return 'RETURNED', ''
    out = dry_compare('auxe6', 'auxe6')
    check('auxe6: train_aux --aux-compare-run <E6 run> passes (hyperparameters == E6 == E1, normalization == E6\'s pinned E1)',
          out[0] == 'DRY_STOP', result=out, control=T.E6_NAME)
    out = dry_compare('auxe6_vs_e1', 'auxe6', ['--aux-compare-run', T.E1_NAME])
    check('auxe6: also passes --aux-compare-run <E1> directly', out[0] == 'DRY_STOP', result=out)
    out = dry_compare('auxr07', 'auxr07')
    check('auxr07: train_aux --aux-compare-run <E1> passes', out[0] == 'DRY_STOP', result=out, control=T.E1_NAME)
    out = dry_compare('neg_lr', 'auxr07', ['--peak-lr', '1e-5'])
    check('negative control: a different peak lr is refused by the compare facility', out[0] == 'ASSERT' and 'hyperparameters differ' in out[1], result=out)
    out = dry_compare('neg_seed', 'auxe6', ['--seed', '43'])
    check('negative control: a different data seed is refused by the compare facility (AUX runs keep seed 42)', out[0] == 'ASSERT' and 'seed' in out[1], result=out)
    for v, r in (('e1twin', r_e1twin), ('e6s43', r_e6s43)):
        val = {**vars(parsed[v]), 'protocol_sha': (C / 'data_protocol.sha256').read_text().strip(), 'tokenizer_sha256': data[v].tokenizer_sha,
               'train_windows': len(r['train_ids']), 'padded_windows': 0, 'transition_windows': int(r['is_transition'].sum())}
        ok = T.check_v3_config(val, v, e1_config, E6M)
        diff = {k: [val[k], e1_config[k]] for k in E6M.E1_KEYS if val[k] != e1_config[k]}
        negs = []
        for bad in ({'steps': 7499}, {'peak_lr': 1e-5}, {'seed': 42}, {'init_params': str(C / 'pi05_base/params')}):
            try:
                T.check_v3_config({**val, **bad}, v, e1_config, E6M)
                negs.append(False)
            except AssertionError:
                negs.append(True)
        check(f'{v}: comparison_pi05_v3 arguments == E1 config on every recipe key except the data seed (the run-time config '
              f'hook), and the hook refuses steps/lr/seed/init changes', ok and diff == {'seed': [43, 42]} and all(negs),
              differences=diff, negative_controls_refused=negs)

    # ---- the run names / units registered in the launchers
    names = {v: T.VARIANTS[v]['name'] for v in T.VARIANTS}
    check('run directories do not exist yet', not any((HERE / 'runs' / nm).exists() for nm in names.values()), names=names)


# ------------------------------------------------------------------ tiny group (subprocesses, dummy model)
def group_tiny():
    scratch = HERE / 'scratch' / f'check_tiny_{TS}'
    scratch.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, 'AUX_TINY_TEST': '1', 'JAX_PLATFORMS': 'cpu', 'CUDA_VISIBLE_DEVICES': '', 'XLA_PYTHON_CLIENT_MEM_FRACTION': '.5'}
    procs = {}
    for v in ('auxe6', 'auxr07'):
        root = scratch / f'tiny_{v}'
        root.mkdir()
        log = (root / 'tiny.log').open('w')
        procs[v] = (subprocess.Popen([sys.executable, '-u', str(HERE / 'train_b2.py'), '--variant', v, '--cpu-tiny-test', str(root),
                                      '--deadline-utc', DL], cwd=str(T.B), env=env, stdout=log, stderr=subprocess.STDOUT), root, log, time.time())
    C = T.C
    for v, (p, root, log, t0) in procs.items():
        try:
            rc = p.wait(timeout=3600)
        except subprocess.TimeoutExpired:
            p.kill()
            rc = 'timeout'
        log.close()
        run = root / 'runs' / T.VARIANTS[v]['name']
        tail = (root / 'tiny.log').read_text()[-1500:]
        check(f'tiny {v}: train_b2.py -> train_aux.py completes on CPU (dummy model, real data, 2 steps)', rc == 0 and (run / 'complete.json').exists(),
              rc=rc, seconds=round(time.time() - t0), log=str(root / 'tiny.log'), tail=tail if rc != 0 else '')
        if not (run / 'config.json').exists():
            continue
        cfg = json.loads((run / 'config.json').read_text())
        comp = json.loads((run / 'complete.json').read_text()) if (run / 'complete.json').exists() else {}
        start = json.loads((run / 'aux_start.json').read_text()) if (run / 'aux_start.json').exists() else {}
        b2 = cfg.get('batch2', {})
        ctl = T.VARIANTS[v]['compare']
        ctl_loss = json.loads((C / 'runs' / ctl / 'progress.jsonl').read_text().splitlines()[0])['train_loss']
        s1 = comp.get('step_checks_vs_control', {}).get('1', {})
        ok = b2.get('variant') == v and b2.get('wrapper_sha256') == T.sha256(HERE / 'train_b2.py') and cfg.get('aux_compare_run') == ctl \
            and s1.get('control_loss') == ctl_loss and comp.get('steps') == 2 and cfg.get('seed') == 42
        info = {'control': ctl, 'step1_control_loss': s1.get('control_loss'), 'aux_beta_arg': cfg.get('aux_beta'),
                'beta': (cfg.get('aux_src') or {}).get('beta'), 'step_program': (cfg.get('aux_src') or {}).get('step_program')}
        if v == 'auxe6':
            e6d = cfg.get('e6_data', {})
            ok = ok and e6d.get('dataset_manifest_sha256') == T.RELABEL_MANIFEST_SHA256 and e6d.get('val_labels') == 'relabeled' \
                and 'RelabelData' in cfg.get('data_access', '') and cfg.get('aux_beta') == 'auto' and cfg.get('aux_ratio_target') == 0.35
            info.update(e6_data_validation_root=e6d.get('validation_root'), data_access=cfg.get('data_access'))
        else:
            r = start.get('batch2_ratio', {})
            ok = ok and cfg['aux_src']['beta'] == 2 * T.AUX_REF_BETA and r.get('beta') == 2 * T.AUX_REF_BETA and 'realized_ratio' in r
            info.update(batch2_ratio=r)
        check(f'tiny {v}: config.json batch2 block, control resolved to {ctl} (step-1 control loss read from it), seed 42, '
              f'beta wiring', ok, **info)


def main():
    group = sys.argv[1] if len(sys.argv) > 1 else 'main'
    assert group in ('main', 'tiny')
    t0 = time.time()
    guarded(group, group_main if group == 'main' else group_tiny)
    passed = all(r['ok'] for r in RESULTS.values())
    out = HERE / 'results' / f'check_b2_{group}.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({'group': group, 'passed': passed, 'utc': TS, 'seconds': time.time() - t0,
                               'checks': RESULTS}, indent=1, default=str))
    print('CHECK_B2', group, 'PASSED' if passed else 'FAILED', f'{sum(r["ok"] for r in RESULTS.values())}/{len(RESULTS)}', out, flush=True)
    sys.exit(0 if passed else 1)


if __name__ == '__main__':
    main()
