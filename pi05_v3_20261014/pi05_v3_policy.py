"""Inference for round-3 runs (2026-10-14): V2Predictor plus the optional phase-counter input.

For runs trained without --phase-input counters (including every v2 run) this is exactly V2Predictor.
pi05_v2_policy.py itself is not modified: the public A endpoint loads it.
"""
import numpy as np
from pi05_v2_policy import V2Predictor, R, M, PROMPT, jax
from pi05_v2_state import transform
from pi05_v3_phase import FEATURES, COUNTERS, constants


class V3Predictor(V2Predictor):
    def __init__(self, run, checkpoint='best'):
        super().__init__(run, checkpoint)
        self.phase_input = self.config.get('phase_input', 'none')
        assert self.phase_input == 'none' or self.phase_input in COUNTERS
        if self.phase_input == 'events':
            assert self.config.get('phase_constants') == constants(), 'pi05_v3_phase constants differ from the trained run'

    def observation(self, images, state, prompts=None, phase=None):
        if self.phase_input == 'none':
            assert phase is None, 'This run was trained without the phase counters'
            return super().observation(images, state, prompts)
        images, state = np.asarray(images), np.asarray(state, dtype=np.float32)
        n = len(state)
        if state.shape != (n, 18) or not np.isfinite(state).all():
            raise ValueError('Expected finite [B,18] state')
        if images.shape != (n, 3, 224, 224, 3) or images.dtype != np.uint8:
            raise ValueError('Expected RGB uint8 [B,3,224,224,3]')
        phase = np.asarray(phase, dtype=np.float32)
        if phase.shape != (n, FEATURES) or not np.isfinite(phase).all() or np.abs(phase).max() > 1:
            raise ValueError('Expected [B,2] phase features in [-1, 1]')
        if prompts is None:
            prompts = [PROMPT] * n
        st = np.clip((state - self.q['state_center']) / self.q['state_scale'], -1, 1)
        st = transform(st, self.state_mode, self.norm['active'])
        st = np.concatenate([st, phase], axis=1).astype(np.float32)
        tokens, masks = zip(*(self.tok.tokenize(p, s) for p, s in zip(prompts, st)))
        if max(np.count_nonzero(m) for m in masks) >= 128:
            raise ValueError('Task/state tokens reach truncation boundary')
        return M.Observation.from_dict({'image': {k: images[:, i] for i, k in enumerate(M.IMAGE_KEYS)},
            'image_mask': {k: np.ones(n, bool) for k in M.IMAGE_KEYS},
            'state': np.pad(st, ((0, 0), (0, 32 - st.shape[1]))),
            'tokenized_prompt': np.array(tokens, dtype=np.int32),
            'tokenized_prompt_mask': np.array(masks, dtype=bool)})

    def predict(self, images, state, key, prompts=None, phase=None):
        """key: a jax PRNG key. Returns raw-unit [B,16,18] actions (inactive dimensions at their training mean)."""
        out = np.asarray(self.sample(self.params, key, jax.device_put(self.observation(images, state, prompts, phase))))[:, :, :18]
        raw = out * self.q['action_scale'] + self.q['action_center']
        raw[:, :, ~self.norm['active']] = self.norm['action_mean'][~self.norm['active']]
        if raw.shape != (len(state), 16, 18) or not np.isfinite(raw).all():
            raise ValueError('Invalid action chunk')
        return raw.astype(np.float32)
