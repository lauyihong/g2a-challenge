#!/usr/bin/env python3
"""CPU check: the installed lerobot 0.6.1 MolmoAct2 preprocessor accepts W/data/task32_e1 (2026-10-20).

Builds the preprocessor the way lerobot_train does (dataset_to_policy_features, dataset_stats=meta.stats,
dataset_meta=meta), runs it on real frames (episode start, mid, end with padded chunk, releases 1 and 2), decodes the
<state_N> tokens from input_ids and compares them with tokens computed by hand from the stored stats
(QUANTILES -> clip [-1,1] -> rint((x+1)/2*255)). Reports token counts, action padding masks and the gripper mask for
normalize_gripper true/false. No model weights are loaded; tokenizer files come from the local snapshot.
"""
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')

import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate
from transformers import PreTrainedTokenizerFast

from lerobot.configs import FeatureType
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.molmoact2.configuration_molmoact2 import MolmoAct2Config
from lerobot.policies.molmoact2.processor_molmoact2 import make_molmoact2_pre_post_processors
from lerobot.utils.feature_utils import dataset_to_policy_features

W = Path('/nvme4/tower-challenge-training/molmoact2_20261020')
CK = W / 'hf_home/hub/models--allenai--MolmoAct2/snapshots/e432d85f6e039edca44afb93c262f3084ab72a9c'
TK = W / 'hf_home/hub/models--allenai--MolmoAct2-FAST-Tokenizer/snapshots/d45593b4c863d0bc1ca064f8b352fa16b75c38e8'
ROOT = W / 'data/task32_e1'
IMG = ['observation.images.left_back', 'observation.images.left_wrist', 'observation.images.back_wrist']
CHUNK = 16


def main():
    t0 = time.monotonic()
    ds = LeRobotDataset('local/tower_task32_e1', root=ROOT, delta_timestamps={'action': [i / 10 for i in range(CHUNK)]})
    feats = dataset_to_policy_features(ds.meta.features)
    inp = {k: v for k, v in feats.items() if v.type != FeatureType.ACTION}
    out = {k: v for k, v in feats.items() if v.type == FeatureType.ACTION}
    stats = ds.meta.stats
    q01 = np.asarray(stats['observation.state']['q01'], np.float32)
    q99 = np.asarray(stats['observation.state']['q99'], np.float32)

    state_all = np.stack(ds.hf_dataset.with_format('numpy')['observation.state']).astype(np.float32)
    ep0_end = int(ds.meta.episodes[0]['dataset_to_index']) - 1
    rel1 = int(np.flatnonzero(state_all[:, 9] == 0)[0])
    rel2 = int(np.flatnonzero(state_all[:, 9] == 1)[0])
    idx = [0, 300, ep0_end, rel1, rel2]
    batch = default_collate([ds[i] for i in idx])
    tok = PreTrainedTokenizerFast(tokenizer_file=str(CK / 'tokenizer.json'))

    report = {'indices': idx, 'policy_input_features': {k: [v.type.name, list(v.shape)] for k, v in inp.items()},
              'policy_output_features': {k: [v.type.name, list(v.shape)] for k, v in out.items()}, 'runs': {}}
    for normalize_gripper in (True, False):
        for action_mode in ('continuous', 'both'):
            cfg = MolmoAct2Config(
                checkpoint_path=str(CK), discrete_action_tokenizer=str(TK), model_dtype='float32',
                chunk_size=CHUNK, n_action_steps=CHUNK, action_mode=action_mode, inference_action_mode='continuous',
                setup_type='PLACEHOLDER setup text', control_mode='absolute joint pose', image_keys=list(IMG),
                normalize_gripper=normalize_gripper, device='cpu', push_to_hub=False,
                input_features=inp, output_features=out)
            pre, _ = make_molmoact2_pre_post_processors(cfg, dataset_stats=stats, dataset_meta=ds.meta)
            b = {k: (v.clone() if torch.is_tensor(v) else list(v) if isinstance(v, list) else v) for k, v in batch.items()}
            res = pre(b)
            shapes = {k: (list(v.shape), str(v.dtype)) if torch.is_tensor(v) else type(v).__name__ for k, v in res.items()}
            ids = res['input_ids']
            mask = res.get('attention_mask')
            got, exp, text0 = [], [], None
            gripper_norm = normalize_gripper
            for j in range(len(idx)):
                row = ids[j][mask[j].bool()] if mask is not None else ids[j]
                text = tok.decode(row.tolist(), skip_special_tokens=False)
                text0 = text0 or text
                got.append([int(m) for m in re.findall(r'<state_(\d+)>', text)])
                x = batch['observation.state'][j].numpy().astype(np.float32)
                n = 2.0 * (x - q01) / (q99 - q01) - 1.0
                if not gripper_norm:
                    n[7] = x[7]                        # 'back_gripper' passes through un-normalized
                n = np.clip(n, -1, 1)
                exp.append(np.clip(np.rint((n + 1) / 2 * 255), 0, 255).astype(int).tolist())
            rec = {'shapes': shapes, 'tokens_per_sample': (mask.sum(1).tolist() if mask is not None else None),
                   'state_tokens': got, 'state_tokens_expected': exp, 'state_tokens_equal': got == exp}
            for key in ('action_horizon_is_pad', 'action_is_pad', 'action_dim_is_pad'):
                if key in res and torch.is_tensor(res[key]):
                    rec[key + '_sum_per_sample'] = res[key].reshape(len(idx), -1).sum(1).tolist()
            if 'action' in res and torch.is_tensor(res['action']):
                a = res['action'][..., :8]
                rec['normalized_action_min_max'] = [float(a.min()), float(a.max())]
            if normalize_gripper and action_mode == 'continuous':
                report['prompt_sample0'] = text0
            report['runs'][f'normalize_gripper={normalize_gripper},action_mode={action_mode}'] = rec
            print('RUN', normalize_gripper, action_mode, 'state_tokens_equal', got == exp, rec.get('tokens_per_sample'), flush=True)
    report['seconds'] = round(time.monotonic() - t0, 1)
    (W / 'logs/check_processor_on_dataset.json').write_text(json.dumps(report, indent=1))
    print('CHECK_DONE', report['seconds'], 's')


if __name__ == '__main__':
    main()
