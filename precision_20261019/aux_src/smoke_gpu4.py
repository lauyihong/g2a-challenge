"""AUX-src real-model smoke on GPU4 (2026-10-19; replaces smoke_gpu5.py after the 18:15 UTC GPU policy change).
Run only through `run_aux.sh smoke4`: GPU4_OPEN must exist; flock gpu4.lock held; CUDA_VISIBLE_DEVICES=4,
XLA_PYTHON_CLIENT_PREALLOCATE=false, triton gemm off; memory fraction 0.9 for the trainer stages (a full training step
of the 3.35 B model needs ~55-70 GB), 0.25 for the checkpoint compatibility stage.

It runs the REAL trainer (train_aux.py, E1's recipe: G42@15000 init, seed 42, batch 8, lr 5e-6 warmup 100, events
counters; --aux-compare-run E1 asserts every hyperparameter except the shortened ones and the bitwise normalization):
  A  beta0  --aux-beta 0, 2 steps, no checkpoint. beta == 0 is the split path (aux_jax.head_step on the pre-update
            parameters, then the unmodified openpi train_step jitted as in comparison_pi05_v3.py). PASS iff the step-1
            AND step-2 action losses equal E1's logged step-1/2 losses BIT-FOR-BIT, the head trained, aux losses finite.
  A0 ctl    only if A is not bit-identical: --aux-off (= comparison_pi05_v3.py's program), 2 steps - tells whether E1's
            own program reproduces E1's logged losses on this card at all (diagnostic, not a pass condition).
  B  auto   --aux-beta auto, 50 pre-fit steps, 4 calibration batches, 4 steps, validation + gate at step 2, final
            checkpoint saved. PASS iff it completes, beta > 0 with realized ratio == 0.35 on the shared parameters
            (all but action_out_proj), the step-1 action loss is E1's within 2e-2 relative (the fused program differs in
            bf16 rounding; exact value recorded), gate_2.json + aux_head/*.npz written, checkpoint keys == E1's.
  C  compat check_ckpt_compat.py on B's final checkpoint (V3Predictor, serve_v4 CamFixCandidate, serve_v6 sample10 and
            zero1): the trained-with-AUX checkpoint loads and serves unchanged.
Writes results/smoke_gpu4_<UTC>.json; scratch runs under scratch/smoke4_runs/<UTC>/ (B's checkpoint ~13 GB; delete
after review). Exit 0 iff A, B and C pass. Never touches comparison/runs (read-only E1 / G42 files).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
B = Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(HERE))
import aux_common as AC  # noqa: E402

PY = str(B / 'comparison/vendor/openpi/.venv/bin/python')
E1 = 'pi05v3_G_events_s42_cont7500_lr5e6_20261015'
G42_15000 = str(B / 'comparison/runs/pi05v3_G_events_s42_20261014/checkpoints/15000/params')
E1_ARGS = ['--seed', '42', '--steps', '7500', '--batch-size', '8', '--peak-lr', '5e-6', '--warmup-steps', '100', '--ema', '0',
           '--state-mode', 'recorded', '--state-noise', '0', '--phase-input', 'events', '--checkpoints', 'best_and_final',
           '--transition-weight', '1', '--pad-end', '0', '--pad-stride', '5', '--eval-every', '500',
           '--init-params', G42_15000, '--aux-compare-run', E1]
TS = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
RUNS = HERE / 'scratch' / 'smoke4_runs' / TS
OUT = HERE / 'results' / f'smoke_gpu4_{TS}.json'
REPORT = {'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'stages': {}, 'checks': {}}


def check(name, ok, **info):
    REPORT['checks'][name] = {'ok': bool(ok), **info}
    print(('PASS ' if ok else 'FAIL ') + name, json.dumps(info, default=AC.json_default)[:1500], flush=True)


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def stage(tag, cmd, fraction, timeout):
    env = dict(os.environ, XLA_PYTHON_CLIENT_MEM_FRACTION=fraction)
    log = HERE / 'logs' / f'smoke4_{tag}_{TS}.log'
    t = time.monotonic()
    print(f'STAGE {tag} start {time.strftime("%H:%M:%S", time.gmtime())} fraction {fraction} log {log}', flush=True)
    with log.open('w') as handle:
        try:
            code = subprocess.run(cmd, cwd=str(B), env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            code = 'timeout'
    sec = round(time.monotonic() - t, 1)
    REPORT['stages'][tag] = {'exit': code, 'seconds': sec, 'log': str(log), 'memory_fraction': fraction}
    print(f'STAGE {tag} exit {code} after {sec} s', flush=True)
    return code, log


def trainer(name, extra):
    return [PY, '-B', '-u', str(HERE / 'train_aux.py'), '--name', name, *E1_ARGS, '--runs-dir', str(RUNS),
            '--deadline-utc', '2026-10-31T00:00:00+00:00', *extra]


def tail(log, n=1500):
    return Path(log).read_text(errors='replace')[-n:]


def main():
    AC.assert_gpu_env()
    RUNS.mkdir(parents=True)
    e1p = {r['step']: r for r in read_jsonl(B / 'comparison/runs' / E1 / 'progress.jsonl')}
    REPORT['e1_logged'] = {s: e1p[s]['train_loss'] for s in (1, 2)}

    # A: beta = 0 (split path) must reproduce E1's step-1 and step-2 losses bit-for-bit.
    code, log = stage('A_beta0', trainer('beta0', ['--steps', '2', '--eval-every', '2', '--aux-compare-ignore', 'steps,eval_every',
                                                     '--aux-beta', '0', '--step1-rtol', '1e-2', '--aux-prefit-steps', '10',
                                                     '--aux-calib-batches', '1', '--aux-gate-step', '99999', '--no-save']), '0.9', 3000)
    a_bit = False
    if code == 0:
        comp = json.loads((RUNS / 'beta0' / 'complete.json').read_text())
        cfg = json.loads((RUNS / 'beta0' / 'config.json').read_text())
        sc = comp['step_checks_vs_control']
        prog = [json.loads(x) for x in (RUNS / 'beta0' / 'progress.jsonl').read_text().splitlines()]
        a_bit = set(sc) == {'1', '2'} and all(v['bit_identical'] for v in sc.values())
        check('A beta=0 (split path): step-1 and step-2 action losses == E1 logged losses BIT-FOR-BIT', a_bit, step_checks=sc)
        check('A beta=0: split program used, head trained (aux loss + head grad finite, > 0)',
              cfg['aux_src']['step_program'].startswith('beta == 0') and all(r['head_grad_norm'] > 0 and r['aux_loss'] > 0 for r in prog),
              step_program=cfg['aux_src']['step_program'], progress=prog)
    else:
        check('A beta=0 run completes', False, exit=code, tail=tail(log))

    if not a_bit:
        code0, log0 = stage('A0_ctl', trainer('ctl', ['--steps', '2', '--eval-every', '2', '--aux-compare-ignore', 'steps,eval_every',
                                                      '--aux-off', '--step1-rtol', '1e-2', '--no-save']), '0.9', 2400)
        if code0 == 0:
            sc0 = json.loads((RUNS / 'ctl' / 'complete.json').read_text())['step_checks_vs_control']
            REPORT['diagnostic_aux_off_vs_e1'] = sc0
            print('DIAG aux-off control vs E1', json.dumps(sc0), flush=True)
        else:
            REPORT['diagnostic_aux_off_vs_e1'] = {'exit': code0, 'tail': tail(log0)}

    # B: beta auto, a few steps with the fused aux step, checkpoint saved.
    code, log = stage('B_auto', trainer('auto', ['--steps', '4', '--eval-every', '2', '--aux-gate-step', '2',
                                                  '--aux-compare-ignore', 'steps,eval_every,checkpoints', '--checkpoints', 'final',
                                                  '--aux-beta', 'auto', '--aux-ratio-target', '0.35', '--step1-rtol', '2e-2',
                                                  '--aux-prefit-steps', '50', '--aux-calib-batches', '4',
                                                  '--aux-save-gate-params', '0']), '0.9', 4800)
    b_ok = False
    if code == 0:
        rd = RUNS / 'auto'
        comp = json.loads((rd / 'complete.json').read_text())
        start = json.loads((rd / 'aux_start.json').read_text())
        cal = start['calibration']
        prog = read_jsonl(rd / 'progress.jsonl')
        gate = json.loads((rd / 'gate_2.json').read_text())
        heads = sorted(p.name for p in (rd / 'aux_head').glob('*.npz'))
        sc = comp['step_checks_vs_control']
        check('B auto: completes, beta calibrated once (> 0), realized ratio == 0.35 on the shared parameters',
              cal['beta'] > 0 and abs(cal['realized_ratio'] - 0.35) < 1e-9,
              beta=cal['beta'], rms_grad_action_shared=cal['rms_grad_action_shared'],
              rms_grad_aux_shared_unweighted=cal['rms_grad_aux_shared_unweighted'], per_batch=cal['per_batch'],
              after_prefit=start['after_prefit'] and {k: start['after_prefit'][k] for k in ('val_r2_y', 'val_r2_x', 'train_r2_y', 'val_slope_y')},
              prefit_last100_loss=start['prefit_last100_loss'])
        check('B auto: step-1 action loss == E1 step 1 within 2e-2 relative (exact value recorded)',
              '1' in sc and sc['1']['rel_diff'] <= 2e-2, step1=sc.get('1'))
        check('B auto: training steps finite; aux path runs (aux loss, head grad, model grad recorded every step)',
              len(prog) >= 2 and all(r.get('aux_loss', 0) > 0 and r.get('head_grad_norm', 0) > 0 for r in prog),
              progress=prog, step2_vs_e1={'auto': next((r['train_loss'] for r in prog if r['step'] == 2), None),
                                          'e1': REPORT['e1_logged'][2]})
        check('B auto: gate_2.json (rule + ridge reference) and head files written; final checkpoint saved',
              {'passed', 'head_r2_y', 'ridge_r2_y', 'required_r2_y'} <= set(gate) and {'prefit.npz', 'final.npz', 'step2.npz'} <= set(heads)
              and comp['final_checkpoint_saved'],
              gate={k: gate[k] for k in ('passed', 'head_r2_y', 'ridge_r2_y', 'required_r2_y')}, heads=heads,
              memory=comp.get('memory'), seconds=comp.get('seconds'))
        b_ok = all(REPORT['checks'][k]['ok'] for k in REPORT['checks'] if k.startswith('B '))
    else:
        check('B auto run completes', False, exit=code, tail=tail(log))

    # C: the AUX-trained checkpoint loads and serves through V3Predictor / serve_v4 / serve_v6 unchanged.
    if b_ok:
        code, log = stage('C_compat', [PY, '-B', '-u', str(HERE / 'check_ckpt_compat.py'), '--run', str(RUNS / 'auto'),
                                       '--checkpoint', 'final'], '0.25', 2400)
        t_c = time.time() - REPORT['stages']['C_compat']['seconds'] - 5
        rep = sorted((p for p in (HERE / 'results' / 'compat').glob('compat_auto_final_*.json') if p.stat().st_mtime >= t_c),
                     key=lambda p: p.stat().st_mtime)
        rep_json = json.loads(rep[-1].read_text()) if rep else None
        check('C compat: B final checkpoint passes check_ckpt_compat (V3Predictor, serve_v4, serve_v6 sample10 + zero1)',
              code == 0 and rep_json is not None and rep_json['passed'], exit=code, report=str(rep[-1]) if rep else None,
              checks={k: v['ok'] for k, v in (rep_json or {}).get('checks', {}).items()})
    REPORT['passed'] = all(c['ok'] for c in REPORT['checks'].values()) and {'A', 'B', 'C'} <= {k[0] for k in REPORT['checks']}
    REPORT['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    REPORT['code_sha256'] = {n: AC.sha256(HERE / n) for n in ('smoke_gpu4.py', 'train_aux.py', 'aux_jax.py', 'aux_common.py', 'check_ckpt_compat.py')}
    REPORT['runs'] = str(RUNS)
    OUT.write_text(json.dumps(REPORT, indent=1, default=AC.json_default))
    print('SMOKE_GPU4', 'PASSED' if REPORT['passed'] else 'FAILED', OUT, flush=True)
    sys.exit(0 if REPORT['passed'] else 1)


if __name__ == '__main__':
    main()
