"""Offline-first full pi0.5 inference; training precision, no optimizer or fallback weights."""
import os
os.environ.setdefault('XLA_FLAGS', '--xla_gpu_enable_triton_gemm=false')
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '.60')
os.environ.update(WANDB_MODE='disabled', HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1')
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
from comparison_pi05 import R, M, PROMPT, pi0_config, tokenizer, jax, nnx

RUN = 'pi05_full_s42_20261012'
CAMERAS = ['left_back_camera', 'left_wrist_camera', 'back_wrist_camera']


class FullPredictor:
    def __init__(self, run=RUN):
        assert jax.device_count() == 1, 'Expose one GPU only'
        self.run = R / 'runs' / run
        self.config = json.loads((self.run / 'config.json').read_text())
        self.best = json.loads((self.run / 'best_metrics.json').read_text())
        assert self.config['frozen'] == 0 and self.config['params'] == 3353433872
        self.checkpoint = self.run / 'checkpoints' / str(self.best['step'])
        assert (self.checkpoint / 'params').is_dir()
        self.q = dict(np.load(self.run / 'pi_normalization.npz'))
        self.norm = dict(np.load(R / 'norms.npz'))
        self.protocol = json.loads((R / 'data_protocol.json').read_text())
        assert self.protocol['cameras'] == CAMERAS
        assert hashlib.sha256((R / 'data_protocol.json').read_bytes()).hexdigest() == self.config['protocol_sha']
        tokpath = Path(os.environ['OPENPI_DATA_HOME']) / 'big_vision/paligemma_tokenizer.model'
        assert tokpath.exists(), 'Offline acceptance requires the existing local tokenizer'
        assert hashlib.sha256(tokpath.read_bytes()).hexdigest() == self.config['tokenizer_sha256']
        self.tok = tokenizer.PaligemmaTokenizer(max_len=128)
        jax.config.update('jax_compilation_cache_dir', str(R / 'jax-cache'))
        mc = pi0_config.Pi0Config(pi05=True, action_horizon=16, action_dim=32,
            max_token_len=128, discrete_state_input=True,
            paligemma_variant='gemma_2b', action_expert_variant='gemma_300m')
        start = time.monotonic()
        # Preserve saved dtypes: converting all weights to bf16 would change this acceptance target.
        params = M.restore_params(self.checkpoint / 'params')
        model = mc.load(params, remove_extra_params=False)
        model.eval()
        self.graph, self.params = nnx.split(model)
        jax.block_until_ready(self.params)
        leaves = jax.tree.leaves(self.params)
        count = sum(x.size for x in leaves)
        assert count == self.config['params']
        finite = jax.jit(lambda tree: jax.numpy.all(jax.numpy.stack([
            jax.numpy.all(jax.numpy.isfinite(x)) for x in jax.tree.leaves(tree)])))(self.params)
        assert bool(finite), 'Non-finite saved parameter'
        self.restore_report = {'passed': True, 'checkpoint': str(self.checkpoint),
            'step': self.best['step'], 'parameters': count, 'array_leaves': len(leaves),
            'dtypes': sorted({str(x.dtype) for x in leaves}), 'all_parameters_finite': True,
            'strict_tree_match': True, 'seconds': time.monotonic() - start,
            'optimizer_loaded': False, 'base_weights_used': False}
        graph = self.graph

        @jax.jit
        def sample(params, rng, observation):
            model = nnx.merge(graph, params)
            model.eval()
            return model.sample_actions(rng, observation, num_steps=10)
        self.sample = sample
        print('FULL_CHECKPOINT_RESTORED', json.dumps(self.restore_report), flush=True)

    def observation(self, images, state, prompts=None):
        images, state = np.asarray(images), np.asarray(state, dtype=np.float32)
        n = len(state)
        if state.shape != (n, 18) or not np.isfinite(state).all():
            raise ValueError('Expected finite [B,18] state')
        if images.shape != (n, 3, 224, 224, 3) or images.dtype != np.uint8:
            raise ValueError('Expected RGB uint8 [B,3,224,224,3]')
        if prompts is None:
            prompts = [PROMPT] * n
        if len(prompts) != n or any(not isinstance(p, str) or not p.strip() for p in prompts):
            raise ValueError('Expected a nonempty task prompt for each observation')
        st = np.clip((state - self.q['state_center']) / self.q['state_scale'], -1, 1)
        tokens, masks = zip(*(self.tok.tokenize(p, s) for p, s in zip(prompts, st)))
        if max(np.count_nonzero(m) for m in masks) >= 128:
            raise ValueError('Task/state tokens reach truncation boundary')
        return M.Observation.from_dict({'image': {k: images[:, i] for i, k in enumerate(M.IMAGE_KEYS)},
            'image_mask': {k: np.ones(n, bool) for k in M.IMAGE_KEYS},
            'state': np.pad(st, ((0, 0), (0, 14))),
            'tokenized_prompt': np.array(tokens, dtype=np.int32),
            'tokenized_prompt_mask': np.array(masks, dtype=bool)})

    def predict(self, images, state, seed=100, prompts=None):
        observation = self.observation(images, state, prompts)
        out = np.asarray(self.sample(self.params, jax.random.key(seed), jax.device_put(observation)))[:, :, :18]
        raw = out * self.q['action_scale'] + self.q['action_center']
        raw[:, :, ~self.norm['active']] = self.norm['action_mean'][~self.norm['active']]
        if raw.shape != (len(state), 16, 18) or not np.isfinite(raw).all():
            raise ValueError('Invalid action chunk')
        return raw.astype(np.float32)


class Policy:
    def __init__(self, predictor=None):
        self.predictor = predictor if predictor is not None else FullPredictor()

    def prepare(self, obs):
        state = np.asarray(obs['state'], dtype=np.float32)
        if state.shape != (18,) or not np.isfinite(state).all():
            raise ValueError('Expected finite 18-D state')
        prompt = obs.get('prompt')
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('Expected nonempty task instruction')
        rgb = []
        for camera in CAMERAS:
            image = np.asarray(obs['images'][camera])
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError('Expected RGB uint8 camera image')
            rgb.append(np.asarray(Image.fromarray(image).resize((224, 224), Image.Resampling.BILINEAR)))
        return np.stack(rgb)[None], state[None], [prompt]

    def infer(self, obs, session):
        images, state, prompts = self.prepare(obs)
        # A new connection is a new episode. Its deterministic RNG sequence is independent.
        step = int(session.get('request_index', 0))
        out = self.predictor.predict(images, state, seed=100 + step, prompts=prompts)[0]
        session['request_index'] = step + 1
        return {'actions': out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8002)
    args = ap.parse_args()
    key = os.environ.get('TOWER_API_KEY')
    if not key:
        raise RuntimeError('Set TOWER_API_KEY for this localhost service')
    sys.path.insert(0, str(R / 'interface'))
    from serve_policy import make_server
    policy = Policy()
    episode = policy.predictor.protocol['split']['validation'][0]
    rgb = np.load(R / 'prepared' / episode / 'images.npy', mmap_mode='r')[0:1]
    state = np.load(R / 'prepared' / episode / 'state.npy', mmap_mode='r')[0:1]
    policy.predictor.predict(rgb, state)
    with make_server(policy, '127.0.0.1', args.port, api_key=key,
        metadata={'scope': 'Task3-2 full pi0.5 offline candidate', 'checkpoint_step': 1750}) as server:
        print('READY_LOCALHOST', args.port, flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
