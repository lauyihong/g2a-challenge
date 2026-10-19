"""Inference for pi0.5 v2 runs: parameter-only checkpoints plus the run's own state preprocessing.

Also loads the frozen run pi05_full_s42_20261012 (state mode 'recorded'), so every model goes
through one evaluation path. Training precision is kept; no optimizer or base-weight fallback.
"""
import os
os.environ.setdefault('XLA_FLAGS', '--xla_gpu_enable_triton_gemm=false')
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '.60')
os.environ.setdefault('TOWER_DEADLINE', '2099-01-01T00:00:00+00:00')
os.environ.update(WANDB_MODE='disabled', HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1')
import hashlib
import json
import numpy as np
from comparison_pi05 import R, M, PROMPT, pi0_config, tokenizer, jax, nnx
from pi05_v2_state import transform

CAMERAS = ['left_back_camera', 'left_wrist_camera', 'back_wrist_camera']


class V2Predictor:
    def __init__(self, run, checkpoint='best'):
        assert jax.device_count() == 1, 'Expose one GPU only'
        assert checkpoint in ('best', 'final')
        self.name, self.run = run, R / 'runs' / run
        self.config = json.loads((self.run / 'config.json').read_text())
        self.state_mode = self.config.get('state_mode', 'recorded')
        meta = self.run / f'{checkpoint}_metrics.json'
        self.step = json.loads(meta.read_text())['step']
        self.checkpoint = self.run / 'checkpoints' / str(self.step) / 'params'
        assert self.checkpoint.is_dir(), self.checkpoint
        self.q = dict(np.load(self.run / 'pi_normalization.npz'))
        self.norm = dict(np.load(R / 'norms.npz'))
        self.protocol = json.loads((R / 'data_protocol.json').read_text())
        assert self.protocol['cameras'] == CAMERAS
        assert hashlib.sha256((R / 'data_protocol.json').read_bytes()).hexdigest() == self.config['protocol_sha']
        self.tok = tokenizer.PaligemmaTokenizer(max_len=128)
        jax.config.update('jax_compilation_cache_dir', str(R / 'jax-cache'))
        mc = pi0_config.Pi0Config(pi05=True, action_horizon=16, action_dim=32,
            max_token_len=128, discrete_state_input=True,
            paligemma_variant='gemma_2b', action_expert_variant='gemma_300m')
        model = mc.load(M.restore_params(self.checkpoint), remove_extra_params=False)
        model.eval()
        self.graph, self.params = nnx.split(model)
        jax.block_until_ready(self.params)
        assert sum(x.size for x in jax.tree.leaves(self.params)) == self.config['params']
        graph = self.graph

        @jax.jit
        def sample(params, rng, observation):
            model = nnx.merge(graph, params)
            model.eval()
            return model.sample_actions(rng, observation, num_steps=10)
        self.sample = sample
        print('V2_CHECKPOINT_RESTORED', json.dumps({'run': run, 'step': self.step, 'state_mode': self.state_mode}), flush=True)

    def observation(self, images, state, prompts=None):
        images, state = np.asarray(images), np.asarray(state, dtype=np.float32)
        n = len(state)
        if state.shape != (n, 18) or not np.isfinite(state).all():
            raise ValueError('Expected finite [B,18] state')
        if images.shape != (n, 3, 224, 224, 3) or images.dtype != np.uint8:
            raise ValueError('Expected RGB uint8 [B,3,224,224,3]')
        if prompts is None:
            prompts = [PROMPT] * n
        st = np.clip((state - self.q['state_center']) / self.q['state_scale'], -1, 1)
        st = transform(st, self.state_mode, self.norm['active'])
        tokens, masks = zip(*(self.tok.tokenize(p, s) for p, s in zip(prompts, st)))
        if max(np.count_nonzero(m) for m in masks) >= 128:
            raise ValueError('Task/state tokens reach truncation boundary')
        return M.Observation.from_dict({'image': {k: images[:, i] for i, k in enumerate(M.IMAGE_KEYS)},
            'image_mask': {k: np.ones(n, bool) for k in M.IMAGE_KEYS},
            'state': np.pad(st, ((0, 0), (0, 14))),
            'tokenized_prompt': np.array(tokens, dtype=np.int32),
            'tokenized_prompt_mask': np.array(masks, dtype=bool)})

    def predict(self, images, state, key, prompts=None):
        """key: a jax PRNG key. Returns raw-unit [B,16,18] actions."""
        out = np.asarray(self.sample(self.params, key, jax.device_put(self.observation(images, state, prompts))))[:, :, :18]
        raw = out * self.q['action_scale'] + self.q['action_center']
        raw[:, :, ~self.norm['active']] = self.norm['action_mean'][~self.norm['active']]
        if raw.shape != (len(state), 16, 18) or not np.isfinite(raw).all():
            raise ValueError('Invalid action chunk')
        return raw.astype(np.float32)
