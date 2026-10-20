"""Build a TEST-ONLY lerobot checkpoint (pretrained_model/) from the base allenai/MolmoAct2 weights, in the layout the
planned training run saves, so that serve_molmo.py's non-dryrun path can be exercised before training produces a
checkpoint: strict loading, the saved pre/post-processors, the identity freeze and the refusal of a changed identity.

What it contains:
- MolmoAct2Config: LoRA on the VLM with a fully trainable action expert, model_dtype float32, 3 cameras at 480x640,
  state 10, action 8, chunk 16, normalize_gripper.
- Stats: the train-split q01/q99 of logs/counter_norm_check.json, and identity stats for the two counters.
- Untrained weights. LoRA B starts at zero, so this checkpoint computes the same function as the base model.
It is written with policy.save_pretrained and pre/postprocessor.save_pretrained, the calls lerobot's save_checkpoint
makes. Never an evaluation candidate. CPU only.
"""
import sys
sys.dont_write_bytecode = True
import json
import time
import pathlib
import importlib.util
import argparse

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
args = ap.parse_args()
SERVE = pathlib.Path(__file__).resolve().parent.parent / 'serve_molmo.py'
spec = importlib.util.spec_from_file_location('serve_molmo', SERVE)
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
S.setup_environment('cpu')
import torch  # noqa: E402
from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy  # noqa: E402
from lerobot.policies.molmoact2.processor_molmoact2 import make_molmoact2_pre_post_processors  # noqa: E402

out = pathlib.Path(args.out) / 'pretrained_model'
assert not out.exists(), out
cfg, stats = S.dryrun_config('cpu', 'float32')
cfg.enable_lora_vlm = True
cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout, cfg.lora_bias = 64, 16, 0.05, 'none'
cfg.setup_type = 'servetest: bimanual arms, only the back arm moves'
cfg.enable_inference_cuda_graph = True
t0 = time.time()
pre, post = make_molmoact2_pre_post_processors(cfg, dataset_stats=stats)
policy = MolmoAct2Policy(cfg)
policy.eval()
n_lora = sum(p.numel() for n, p in policy.named_parameters() if 'lora_' in n)
lora_b_zero = all(float(p.abs().max()) == 0.0 for n, p in policy.named_parameters() if 'lora_B' in n)
t1 = time.time()
out.mkdir(parents=True)
policy.save_pretrained(out)
pre.save_pretrained(out)
post.save_pretrained(out)
files = {p.name: p.stat().st_size for p in sorted(out.iterdir())}
print('FAKE_CKPT', json.dumps(dict(out=str(out), build_s=round(t1 - t0, 1), save_s=round(time.time() - t1, 1), lora_params=n_lora,
                                    lora_B_all_zero=lora_b_zero, files=files)), flush=True)
