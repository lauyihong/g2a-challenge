"""Reference values from augmax (openpi venv, JAX on CPU) for test_tower_aug.py. Read-only use of that venv.

Run: CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu <openpi .venv>/bin/python ref_augmax_colorjitter.py <out.npz>
"""

import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import numpy as np
from augmax.functional.colorspace import adjust_brightness, adjust_contrast
from augmax.utils import hsv_to_rgb, rgb_to_hsv

rng = np.random.default_rng(0)
img = rng.random((48, 64, 3)).astype(np.float32)
img[0, :8] = 0.5  # grays (range 0)
img[1, :8] = 0.0  # black (value 0)
img[2, :8] = [1.0, 1.0, 0.2]  # tie between R and G
img[3, :8] = [0.2, 0.9, 0.9]  # tie between G and B
img[4, :8] = 1.0
amounts = np.array(
    [[0.0, 0.0, 0.0], [0.25, 0.3, 0.07], [-0.27, -0.35, -0.09], [0.1, -0.2, 0.05], [-0.05, 0.39, -0.01], [0.3, 0.4, 0.1], [-0.3, -0.4, -0.1]],
    dtype=np.float32,
)


def pix(p, b, c, h):
    hue, sat, val = rgb_to_hsv(p)
    val = adjust_brightness(val, b)
    val = adjust_contrast(val, c)
    hue = hue + h
    return hsv_to_rgb(hue, sat, val)


f = jax.jit(jax.vmap(jax.vmap(pix, in_axes=(0, None, None, None)), in_axes=(0, None, None, None)))
outs = np.stack([np.asarray(f(img, *a)) for a in amounts])
hsv = jax.vmap(jax.vmap(rgb_to_hsv))(img)
np.savez(sys.argv[1], img=img, amounts=amounts, outs=outs, hue=np.asarray(hsv[0]), sat=np.asarray(hsv[1]), val=np.asarray(hsv[2]),
         jax_version=jax.__version__)
print("wrote", sys.argv[1], outs.shape, "jax", jax.__version__, "backend", jax.default_backend())
