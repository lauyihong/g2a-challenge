"""tower-infer-v1 server for the MT3 runs, loader v2 (2026-10-23): serve_mt3.py (mt3-loader-v1, not edited) with a wider
pinned allow-list and a second accepted mix-trainer sha. Copy-and-extend: serve_mt2.py, serve_mt3.py and mt_phase.py are
not edited; this file is serve_mt3.py's text with exactly the changes V1-V3 below.

User decision 2026-10-23 ~16:50Z: official endpoints for A-final and A+ (30 Hz, through serve_mt3_30hz_v2.py) and a
replica evaluation of A-final. Run B is being rerun with comparison_mt/train_mt_v2_mix_v2.py (sha 442cf062..., only
difference to train_mt_v2_mix.py: GPU6 may be in --allowed-gpus; PREREG_MT3B_ADDENDUM_B/C), whose config.json records
code_sha256['train_mt_v2_mix.py'] = 442cf062....

  V1 RUNS (pinned allow-list) adds run A+ pi05mt3a2_t123_events_offsets_s42_20261023: aux False, phase input events,
     init_params = run A's FINAL params (comparison_mt/runs/pi05mt3a_t123_events_offsets_s42_20261022/checkpoints/16800/
     params, launch_mt3_v3.sh a2). Runs A and B are pinned as in serve_mt3.py.
  V2 trainer: config code_sha256['train_mt_v2_mix.py'] must be one of MIX_TRAINER_SHAS = {6ae80c0c... (train_mt_v2_mix.py,
     runs A / A+), 442cf062... (train_mt_v2_mix_v2.py, run B rerun)}, and code_sha256['train_mt_v2.py (original, read
     only)'] == serve_mt2.TRAINER_SHA (55e88a16...) as before. Both trainer files are among the frozen sources.
  V3 names: VERSION 'mt3-loader-v2' (enters the identity through inference_setting:mt3_loader), this file instead of
     serve_mt3.py in the artifact entries and sources. Identities therefore differ from any serve_mt3.py identity.
Everything else is serve_mt3.py unchanged: MT3Predictor checks (complete.json ok + schedule completed + not stopped early,
final == steps, mt_phase, mt_prompt, tokenizer, protocol, norms, prompts, cameras, max tokens, parameter count), params
from checkpoints/<step>/params only (aux_params never read, hashed or loaded), artifact entries, freeze, name rules, main
(serve_mt2's GPU guard for the 10 Hz server). Composable with the 30 Hz execution layer only through serve_mt3_30hz_v2.py.
CPU test mode (tests only): MT2_CPU_TEST=1, as serve_mt2.py. Tests: tests/test_mt3_v2.py.
"""
import os
import re
import sys
import json
import time
import asyncio
import hashlib
import argparse
import pathlib

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
THIS = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE))
import serve_mt2 as S  # noqa: E402  (unchanged)
assert pathlib.Path(S.__file__).resolve() == HERE / 'serve_mt2.py', S.__file__
np, A, mt_phase, mt_prompt, jax = S.np, S.A, S.mt_phase, S.mt_prompt, S.jax
B, H, MT, OUT = S.B, S.H, S.MT, S.OUT
M, pi0_config = S.M, S.pi0_config
CPU_TEST = S.CPU_TEST

VERSION = 'mt3-loader-v2'
MIX_TRAINERS = {   # V2: accepted code_sha256['train_mt_v2_mix.py'] values -> the trainer file that has that sha
    '6ae80c0ce1f2d790e3376de4beae046719a19d97ed515c047a8de88251cd568f': MT / 'train_mt_v2_mix.py',      # runs A, A+
    '442cf0628def053d70e9802cfbdd9dec3887120476a0ccc5e92f5a4ea362093f': MT / 'train_mt_v2_mix_v2.py',   # run B rerun
}
MIX_TRAINER_SHAS = tuple(sorted(MIX_TRAINERS))
MIX_KEY, ORIG_KEY = 'train_mt_v2_mix.py', 'train_mt_v2.py (original, read only)'
STAGE2_INIT = str(S.RUN_STAGE2 / 'checkpoints/19200/params')
A_FINAL_INIT = str(MT / 'runs/pi05mt3a_t123_events_offsets_s42_20261022/checkpoints/16800/params')
RUNS = {   # V1: pinned allow-list
    'pi05mt3a_t123_events_offsets_s42_20261022': dict(aux=False, init_params=STAGE2_INIT, phase_input='events'),
    'pi05mt3a2_t123_events_offsets_s42_20261023': dict(aux=False, init_params=A_FINAL_INIT, phase_input='events'),
    'pi05mt3b_t123_events_offsets_sf_s42_20261022': dict(aux=True, init_params=STAGE2_INIT, phase_input='events'),
}
REFUSED_KEYS = ('pi05-mt2', 'pi05-mt2h', 'pi05-mt2g', 'eval-mt2sim', 'v007-mt2-s2-mean8', 'pi05-mt2lcs', 'eval-mt2lcs',
                'pi05-mt2i30', 'eval-mt2i30', 'eval-mt2i30b')


def loader_setting():
    """What the relaxed loader accepts (enters the identity as inference_setting:mt3_loader)."""
    return dict(version=VERSION, trainer={MIX_KEY: list(MIX_TRAINER_SHAS), ORIG_KEY: S.TRAINER_SHA},
                runs={k: dict(v) for k, v in sorted(RUNS.items())}, params='checkpoints/<step>/params only',
                aux_params='ignored (never read, hashed or loaded)')


class MT3Predictor(S.MT2Predictor):
    """serve_mt2.MT2Predictor for the pinned mt3 runs (serve_mt3.py X1 with V1/V2). Inference methods are inherited."""

    def __init__(self, run, checkpoint='final', load_params=True, test_step=None, test_root=None):
        if (test_step is not None or test_root is not None) and not CPU_TEST:
            raise AssertionError('test_step / test_root are for MT2_CPU_TEST=1 only')
        # ---- serve_mt2.py:265-280 (complete.json / checkpoint checks), test_step / test_root: CPU tests only
        assert checkpoint in ('best', 'final')
        self.run = pathlib.Path(run).resolve()
        if test_root is None:
            assert self.run.parent == MT / 'runs', self.run
            assert self.run.name in RUNS, f'not an allowed mt3 run: {self.run.name} (allowed: {sorted(RUNS)})'
        else:
            assert self.run.parent == pathlib.Path(test_root).resolve(), self.run
        self.name = self.run.name
        self.config = json.loads((self.run / 'config.json').read_text())
        if test_step is None:
            self.complete = json.loads((self.run / 'complete.json').read_text())
            c = self.complete
            assert c['ok'] and c.get('schedule_completed') and not c.get('stopped_early'), 'run did not complete'
            assert c['steps'] == self.config['steps'], (c['steps'], self.config['steps'])
            self.checkpoint_kind = checkpoint
            self.step = json.loads((self.run / f'{checkpoint}_metrics.json').read_text())['step']
            assert str(self.step) in [str(x) for x in c.get('checkpoints', [self.step])], (self.step, c.get('checkpoints'))
            if checkpoint == 'final':
                assert self.step == c['steps'], (self.step, c['steps'])
        else:                                     # CPU test: an eval checkpoint of a run still training
            self.complete = None
            self.checkpoint_kind = f'test_step:{int(test_step)}'
            self.step = int(test_step)
        self.checkpoint = self.run / 'checkpoints' / str(self.step) / 'params'
        assert self.checkpoint.is_dir(), self.checkpoint
        self.aux_params_dir = self.checkpoint.parent / 'aux_params'
        # Counter input: the run must have been trained with exactly this mt_phase.
        assert self.config['phase_input'] == 'events', self.config.get('phase_input')
        mt_phase.check_constants(self.config['phase_constants'])
        assert S.sha(S.MT_PHASE_PATH) == self.config['phase_module_sha256'] == self.config['code_sha256']['mt_phase.py']
        # ---- V2: one of the accepted mix trainers (serve_mt2.py:285), and the allow-list pin (V1)
        cs = self.config['code_sha256']
        assert cs.get(MIX_KEY) in MIX_TRAINER_SHAS, \
            f'run not trained by an accepted mix trainer {[s[:8] for s in MIX_TRAINER_SHAS]}: {cs.get(MIX_KEY)}'
        assert cs.get(ORIG_KEY) == S.TRAINER_SHA, f'mix trainer of this run was not derived from train_mt_v2.py {S.TRAINER_SHA[:8]}'
        assert 'train_mt_v2.py' not in cs, 'a train_mt_v2.py run: use serve_mt2.py'
        if test_root is None:
            pin = RUNS[self.name]
            assert self.config['name'] == self.name, (self.config['name'], self.name)
            assert self.config['init_params'] == pin['init_params'], self.config['init_params']
            assert self.config['phase_input'] == pin['phase_input']
            assert bool(self.config.get('aux_loss_module')) == pin['aux'], self.config.get('aux_loss_module')
        self.mt3 = dict(run=self.name, pinned=test_root is None, mix=self.config.get('mix'),
                        offset_roots=self.config.get('offset_roots'), aux_loss_module=self.config.get('aux_loss_module'),
                        aux_loss_weight=self.config.get('aux_loss_weight'), init_params=self.config.get('init_params'),
                        aux_params='ignored' + (' (present beside the params)' if self.aux_params_dir.exists() else ' (none)'),
                        trainer={MIX_KEY: cs.get(MIX_KEY), ORIG_KEY: cs.get(ORIG_KEY)})
        # ---- serve_mt2.py:286-328 unchanged
        assert S.sha(S.MT_PROMPT_PATH) == self.config['code_sha256']['mt_prompt.py'], 'mt_prompt.py changed since training'
        assert S.sha(S.TOKENIZER) == self.config['tokenizer_sha256']
        self.protocol_path = MT / 'data_protocol_mt.json'
        assert S.sha(self.protocol_path) == self.config['protocol_sha256'], 'data protocol changed since training'
        self.norms_path = self.run / 'norms_mt.npz'
        assert S.sha(self.norms_path) == self.config['norms_sha256'], 'norms changed since training'
        norms = dict(np.load(self.norms_path))
        pi_norm = dict(np.load(self.run / 'pi_normalization.npz'))
        self.q = {k: norms[k] for k in S.Q_KEYS}
        for k in S.Q_KEYS:
            assert self.q[k].dtype == np.float32 and self.q[k].shape == (S.DIMS,) and np.array_equal(self.q[k], pi_norm[k]), k
        self.tasks = list(self.config['task_order'])
        assert self.tasks == sorted(S.TASKS), self.tasks
        self.active = {t: norms['active_' + t].astype(bool) for t in self.tasks}
        self.fill = {t: norms['action_mean_' + t].astype(np.float32) for t in self.tasks}
        assert np.array_equal(norms['active_union'], np.any([self.active[t] for t in self.tasks], axis=0))
        self.prompts = {t: mt_prompt.training_prompt(t) for t in self.tasks}
        assert self.prompts == self.config['prompts'], 'prompt rule differs from training'
        assert self.config['cameras'] == dict(zip(M.IMAGE_KEYS, A.CAMERAS)), self.config['cameras']
        assert max(self.config['max_tokens'].values()) < S.MAX_TOKENS
        self.tok = S.tokenizer.PaligemmaTokenizer(max_len=S.MAX_TOKENS)
        mesh = S.sharding.make_mesh(1)
        self.ds = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(S.sharding.DATA_AXIS))
        self.graph = self.params = self.sample = None
        if load_params:
            assert jax.device_count() == 1, 'Expose one GPU only'
            mc = pi0_config.Pi0Config(pi05=True, action_horizon=S.HORIZON, action_dim=32, max_token_len=S.MAX_TOKENS,
                                      discrete_state_input=True, paligemma_variant='gemma_2b',
                                      action_expert_variant='gemma_300m')
            model = mc.load(M.restore_params(self.checkpoint), remove_extra_params=False)
            model.eval()
            self.graph, self.params = S.nnx.split(model)
            jax.block_until_ready(self.params)
            assert sum(x.size for x in jax.tree.leaves(self.params)) == self.config['params']
            graph = self.graph

            @jax.jit
            def sample(params, rng, observation):          # train_mt_v2.py make_sampler
                model = S.nnx.merge(graph, params)
                model.eval()
                return model.sample_actions(rng, observation, num_steps=10)
            self.sample = sample
            print('MT2_CHECKPOINT_RESTORED', json.dumps({'run': self.name, 'step': self.step, 'tasks': self.tasks,
                                                         'loader': VERSION}), flush=True)


def artifact_entries(predictor, mode):
    """serve_mt3.py X2 (V3: this file): serve_mt2's entries + the loader setting + this file."""
    entries = [dict(e) for e in S.artifact_entries(predictor, mode)]
    assert not any('aux_params' in e['path'] for e in entries), 'aux_params must never enter the identity'
    assert not any(e['path'] == 'inference_setting:mt3_loader' for e in entries)
    entries.append(dict(path='inference_setting:mt3_loader', bytes=0,
                        sha256=hashlib.sha256(json.dumps(loader_setting(), sort_keys=True).encode()).hexdigest()))
    entries.append(dict(path=str(THIS.relative_to(B)), bytes=THIS.stat().st_size, sha256=S.sha(THIS)))
    return entries


def identity_of(entries):
    return 'sha256:' + hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def trainer_sources():
    return [MIX_TRAINERS[s] for s in MIX_TRAINER_SHAS]


def freeze(predictor, policy_id, track_path, track, out, transforms_checked, gpu, mode):
    """serve_mt3.py X3 with V2/V3 (both mix trainers and this file among the sources)."""
    entries = artifact_entries(predictor, mode)
    identity = identity_of(entries)
    sources = [H / 'tower_current_adapter.py', H / 'official/tower_protocol.py', B / 'comparison_pi05.py',
               MT / 'train_mt_v2.py', *trainer_sources(), S.MT_PROMPT_PATH, S.MT_PHASE_PATH, S.PI0_PY,
               pathlib.Path(S.__file__).resolve(), THIS]
    variants = [v['id'] for v in track['variants']]
    manifest = dict(
        kind='pi05-mt3', policy_id=policy_id, run=predictor.name, checkpoint=predictor.checkpoint_kind,
        checkpoint_step=predictor.step, artifact_identity=identity,
        identity_algorithm='sha256(canonical JSON sorted file manifest; UTF8; sort_keys=True; separators comma/colon)',
        artifacts=entries, sources={str(p): S.sha(p) for p in sources},
        track_path=str(track_path), track_sha256=S.sha(track_path), track_id=track.get('id'), track_official=track.get('official'),
        track_variants=variants, bounds=dict(action_lower=track['action_lower'], action_upper=track['action_upper'],
                                             source='track file (track-level, shared by all variants)'),
        plugin=S.PLUGIN, plugin_version=S.plugin_version(mode), inference_mode=mode, inference_mode_spec=S.MODES[mode],
        seed_mode=S.MODES[mode]['seed_mode'], camera_transforms=S.CAMERA_TRANSFORMS,
        camera_transforms_checked_hdf5_per_task=transforms_checked,
        phase_input='events', phase_constants=predictor.config['phase_constants'], phase_module_sha256=S.PHASE_SHA,
        state_layout=f'model state [32] = clip((s - q01q99 center) / scale, -1, 1) [18] + mt_phase counters [3] + 0 x {S.STATE_PAD}',
        prompt_rule=mt_prompt.RULE, served_prompts={v['id']: mt_prompt.prompt_for(v['id'], v['instruction']) for v in track['variants']},
        training_prompts=predictor.prompts,
        instruction_check={v['id']: mt_prompt.check_instruction(v['id'], v['instruction']) for v in track['variants']},
        state_mapping='[jp[0], g[0], jp[1], g[1], lift_L=0, lift_B=0] -> clip((s - q01q99 center) / scale, -1, 1)',
        inactive_dims={t: [int(i) for i in np.flatnonzero(~predictor.active[t])] for t in variants},
        observation_keys_read=S.OBSERVATION_KEYS_READ, own_history_read=S.OWN_HISTORY_READ,
        done_hold='not offered (serve_mt.py offers none)', mt3=dict(predictor.mt3, loader=loader_setting()), gpu=gpu)
    if out.exists():
        old = json.loads(out.read_text())
        assert old['artifact_identity'] == identity and old['policy_id'] == policy_id, 'Frozen candidate changed'
        assert old['track_sha256'] == manifest['track_sha256'], 'Track changed under the same key: use a new --key'
    else:
        out.write_text(json.dumps(manifest, indent=2))
    return manifest


def check_names(key, policy_id, run):
    """serve_mt3.py X4 argument rules: a key and policy id of their own naming mt3, an allowed run."""
    assert re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', policy_id) and re.fullmatch(r'[A-Za-z0-9_.-]{1,64}', key)
    assert 'mt3' in key and key not in REFUSED_KEYS, 'use a key of its own containing "mt3"'
    assert 'mt3' in policy_id.lower(), 'the policy id must name the mt3 model'
    r = pathlib.Path(run)
    r = r if r.is_absolute() else MT / 'runs' / r
    assert r.resolve().parent == MT / 'runs' and r.name in RUNS, f'not an allowed mt3 run: {run}'
    return r


async def main():
    """serve_mt3.py X4: serve_mt2.main with MT3Predictor, this freeze and the name rules (10 Hz; serve_mt2's GPU guard)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--key', required=True, help='name of the frozen manifest and obslog in serve/ (must contain "mt3")')
    ap.add_argument('--policy-id', required=True)
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--run', required=True, help=f'one of {sorted(RUNS)} (comparison_mt/runs)')
    ap.add_argument('--checkpoint', choices=['best', 'final'], default='final')
    ap.add_argument('--inference-mode', choices=list(S.MODES), default=S.DEFAULT_MODE)
    ap.add_argument('--track', type=pathlib.Path, default=H / 'task3-2_track_10hz.json',
                    help='track.json whose variants, bounds and cameras are served (default: official Task3-2 10 Hz)')
    args = ap.parse_args()
    assert not CPU_TEST, 'MT2_CPU_TEST is for tests only'
    run = check_names(args.key, args.policy_id, args.run)
    gpu = S.gpu_guard()
    track_path = args.track.resolve()
    track = json.loads(track_path.read_text())
    OUT.mkdir(exist_ok=True)
    predictor = MT3Predictor(run, args.checkpoint)
    transforms_checked = S.check_camera_transforms(json.loads(predictor.protocol_path.read_text()))
    owner = S.gpu_owner_check(gpu)
    S.check_track(track, predictor)
    manifest = freeze(predictor, args.policy_id, track_path, track, OUT / f'{args.key}_manifest.json', transforms_checked,
                      dict(gpu, owner_check=owner), args.inference_mode)
    A.PLUGIN, A.VERSION = S.PLUGIN, S.plugin_version(args.inference_mode)   # this process only
    shared = S.MT2Candidate.build(track, manifest, predictor, args.inference_mode)
    for v in track['variants']:
        r = mt_prompt.check_instruction(v['id'], v['instruction'])
        if not r['matches_official']:
            print('WARNING_INSTRUCTION_DIFFERS_FROM_TRAINING', json.dumps(r), flush=True)
    S.warm_up(shared, track)
    (OUT / 'obslog').mkdir(exist_ok=True)
    log = (OUT / 'obslog' / f'{args.key}.jsonl').open('a')
    handle = S.connection_handler(shared, log, time.strftime('%Y%m%dT%H%M%S', time.gmtime()))
    from websockets.asyncio.server import serve
    async with serve(handle, '127.0.0.1', args.port, compression=None, max_size=A.MAX_BYTES, ping_timeout=None):
        print('READY_LOCALHOST', args.port, manifest['policy_id'], args.inference_mode, manifest['artifact_identity'][:23],
              'run=' + predictor.name, 'step=' + str(predictor.step), 'variants=' + ','.join(manifest['track_variants']),
              flush=True)
        await asyncio.Future()


if __name__ == '__main__':
    asyncio.run(main())
