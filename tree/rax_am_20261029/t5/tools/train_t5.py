"""RAX-AM Task5 training (Aliyun GPU3 only): skill executor + skill selector (current-skill classifier and
remaining-rows head) for one variant. Exports numpy weights (src/am_common.NumpyMLP format) + sha256.

Executor: features (skill one-hot, progress in skill, measured joints + widths, own last command minus measured,
events3, perceived source / destination offsets) -> the next 16 rows of the joint16 command as deltas to the measured
joints/widths (normalised per skill). Training samples are drawn on the GPU from demo + RAX-retargeted trajectories:
  * consistent-shift noise (DART-style): measured joints and own last command shifted together, label stays the
    absolute command (teaches returning to the demonstrated path);
  * load-sag noise in place / align / insert: an extra command-minus-measured gap along the working arm's vertical
    joint direction, label = command + that gap (teaches the joint-FK sag correction as a learned correction);
  * late-switch samples: the skill pointer is still the previous skill for the first rows of the next one (label = the
    actual continuation, remaining-rows target 0).
usage: train_t5.py VARIANT DATA_DIR OUT_DIR [--steps N] [--tag TAG] [--no-sag]
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
import am_common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('variant')
ap.add_argument('data')
ap.add_argument('out')
ap.add_argument('--steps', type=int, default=60000)
ap.add_argument('--batch', type=int, default=4096)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--width', type=int, default=1024)
ap.add_argument('--blocks', type=int, default=4)
ap.add_argument('--sel-width', type=int, default=512)
ap.add_argument('--sel-blocks', type=int, default=3)
ap.add_argument('--noise', type=float, default=0.004)
ap.add_argument('--gap-noise', type=float, default=0.0)
ap.add_argument('--shift-prob', type=float, default=0.6)
ap.add_argument('--sag-mm', type=float, default=5.0)
ap.add_argument('--no-sag', action='store_true')
ap.add_argument('--tag', default='v1')
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
V = a.variant
torch.manual_seed(a.seed)
np.random.seed(a.seed)
dev = torch.device('cuda')
torch.backends.cuda.matmul.allow_tf32 = True
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
G = C.n_skills(V)
CH = C.CHUNK


def load(split):
    z = np.load(Path(a.data) / f'data_{V}_{split}.npz')
    D = {k: torch.as_tensor(z[k]).to(dev) for k in ('cmd', 'q', 'off', 'L', 'base', 'g', 'ks', 'rem', 'ev3', 'vz')}
    D['g'], D['ks'], D['rem'] = D['g'].long(), D['ks'].long(), D['rem'].long()
    D['dur_med'] = torch.as_tensor(z['dur_med'], dtype=torch.float32, device=dev)
    D['N'] = len(z['L'])
    return D


TR, VA = load('train'), load('validation')
dur_med = TR['dur_med']
ARM_MASK = torch.zeros(16, device=dev)
ARM_MASK[0:7] = 1
ARM_MASK[8:15] = 1
TGT_OF_G = torch.arange(G, device=dev) // C.NP
SLOW = torch.tensor([C.PHASES[g % C.NP] in C.SLOW_PHASES for g in range(G)], device=dev)


def tau_feats(ks, g):
    tau = torch.clamp(ks.float() / dur_med[g], 0, 1.6)
    m = torch.arange(1, C.N_FOURIER + 1, device=dev).float()
    x = torch.pi * m[None] * tau[:, None] / 1.6
    return torch.cat([tau[:, None], torch.sin(x), torch.cos(x), torch.clamp(ks.float(), max=900)[:, None] / 300.0], 1)


def sample(D, B, noise=True, idx=None):
    if idx is None:
        n = torch.randint(0, D['N'], (B,), device=dev)
        t = (torch.rand(B, device=dev) * D['L'][n].float()).long()
    else:
        n, t = idx
    bi = D['base'][n]
    g, ks, rem = D['g'][bi, t], D['ks'][bi, t], D['rem'][bi, t]
    late = torch.zeros(B, dtype=torch.bool, device=dev)
    if noise:  # late-switch samples: pointer still on the previous skill
        late = (torch.rand(B, device=dev) < 0.12) & (ks < 24) & (g > 0)
        prev_end = (t - ks - 1).clamp(min=0)
        dprev = D['ks'][bi, prev_end] + 1
        ks = torch.where(late, ks + dprev, ks)
        g = torch.where(late, g - 1, g)
        rem = torch.where(late, torch.zeros_like(rem), rem)
    q = D['q'][n, t].clone()
    last = D['cmd'][n, (t - 1).clamp(min=0)].clone()
    last = torch.where((t == 0)[:, None], q, last)
    lab = D['cmd'][n[:, None], t[:, None] + torch.arange(CH, device=dev)[None]].clone()  # [B,16,16]
    if noise:
        sh = (torch.rand(B, device=dev) < a.shift_prob).float()[:, None] * torch.where(torch.rand(B, device=dev) < 0.5, 1.0, 0.3)[:, None]
        eps = torch.randn(B, 16, device=dev) * a.noise * ARM_MASK * sh
        epsw = torch.randn(B, 16, device=dev) * 0.0005 * (1 - ARM_MASK) * sh
        q = q + eps + epsw
        last = last + eps + epsw
        if a.gap_noise > 0:  # v2: own last command perturbed alone, label unchanged (do not amplify command errors)
            gn = (torch.rand(B, device=dev) < 0.7).float()[:, None]
            last = last + gn * (torch.randn(B, 16, device=dev) * a.gap_noise * ARM_MASK
                                + torch.randn(B, 16, device=dev) * 0.002 * (1 - ARM_MASK))
        if not a.no_sag:
            s = (torch.rand(B, device=dev) * 2 - 1) * a.sag_mm / 1000.0
            on = (SLOW[g] & (torch.rand(B, device=dev) < 0.4)).float()[:, None]
            delta = s[:, None] * D['vz'][bi, t] * on
            unc = (torch.rand(B, device=dev) < 0.5).float()[:, None]
            q = q - delta * unc
            last = last + delta * (1 - unc)
            lab = lab + delta[:, None, :]
    gap = last - q
    off = D['off'][n, TGT_OF_G[g]] / torch.as_tensor(C.OFF_SCALE, dtype=torch.float32, device=dev)
    ev3 = D['ev3'][bi, t]
    obs = torch.cat([q, gap, ev3, off], 1)
    oh = torch.nn.functional.one_hot(g, G).float()
    tf = tau_feats(ks, g)
    xe = torch.cat([oh, tf, obs], 1)
    xc = torch.cat([obs, (t.float().clamp(max=6000) / 3000.0)[:, None]], 1)
    xr = torch.cat([oh, tf, xc], 1)
    y = (lab - q[:, None, :]).reshape(B, CH * 16)
    yr = rem.clamp(max=C.REM_CAP).float() / C.REM_CAP
    gc = D['g'][bi, t]  # the true current skill (classifier label; unaffected by the late pointer)
    return dict(xe=xe, xc=xc, xr=xr, y=y, g=g, gc=gc, yr=yr, q=q, lab=lab, n=n, t=t)


class Block(nn.Module):
    def __init__(self, w, h):
        super().__init__()
        self.ln = nn.LayerNorm(w)
        self.fc1 = nn.Linear(w, h)
        self.fc2 = nn.Linear(h, w)

    def forward(self, x):
        return x + self.fc2(nn.functional.silu(self.fc1(self.ln(x))))


class MLP(nn.Module):
    def __init__(self, din, dout, w, nb, mu, sd):
        super().__init__()
        self.register_buffer('in_mu', mu)
        self.register_buffer('in_sd', sd)
        self.inp = nn.Linear(din, w)
        self.blocks = nn.ModuleList([Block(w, 2 * w) for _ in range(nb)])
        self.ln_out = nn.LayerNorm(w)
        self.out = nn.Linear(w, dout)
        self.skip = nn.Linear(din, dout, bias=False)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.nb = nb

    def forward(self, x):
        x = (x - self.in_mu) / self.in_sd
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        return self.out(nn.functional.silu(self.ln_out(h))) + self.skip(x)

    def export(self, path, extra):
        d = {k: v.detach().cpu().double().numpy() for k, v in self.state_dict().items()}
        d['n_blocks'] = np.array([self.nb])
        d.update(extra)
        np.savez(path, **d)
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def norm_stats(x, n_plain):
    """mean / sd of the observation part (q16, gap16); one-hot / progress / ev3 / offsets stay as they are."""
    mu = torch.zeros(x.shape[1], device=dev)
    sd = torch.ones(x.shape[1], device=dev)
    s = slice(n_plain, n_plain + 32)
    mu[s] = x[:, s].mean(0)
    sd[s] = x[:, s].std(0).clamp(min=1e-3)
    return mu, sd


# ---- statistics from noisy samples
with torch.no_grad():
    S = [sample(TR, 8192) for _ in range(60)]
    XE = torch.cat([s['xe'] for s in S])
    XC = torch.cat([s['xc'] for s in S])
    XR = torch.cat([s['xr'] for s in S])
    Y = torch.cat([s['y'] for s in S])
    GG = torch.cat([s['g'] for s in S])
    ntf = G + 2 * C.N_FOURIER + 2
    mu_e, sd_e = norm_stats(XE, ntf)
    mu_c, sd_c = norm_stats(XC, 0)
    mu_r, sd_r = norm_stats(XR, ntf)
    out_mu = torch.zeros(G, CH * 16, device=dev)
    out_sd = torch.ones(G, CH * 16, device=dev)
    for g in range(G):
        m = GG == g
        if m.sum() > 50:
            out_mu[g] = Y[m].mean(0)
            out_sd[g] = Y[m].std(0).clamp(min=2e-4)
    del S, XE, XC, XR, Y, GG

ex = MLP(mu_e.numel(), CH * 16, a.width, a.blocks, mu_e, sd_e).to(dev)
cl = MLP(mu_c.numel(), G, a.sel_width, a.sel_blocks, mu_c, sd_c).to(dev)
rm = MLP(mu_r.numel(), 1, a.sel_width, a.sel_blocks, mu_r, sd_r).to(dev)
params = list(ex.parameters()) + list(cl.parameters()) + list(rm.parameters())
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 1000) * (0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * min(s, a.steps) / a.steps))))

# fixed validation batch: chunk-aligned rows of every validation trajectory, no noise
vn, vt = [], []
for n in range(VA['N']):
    T = int(VA['L'][n])
    for t in range(0, T, 8):
        vn.append(n)
        vt.append(t)
VIDX = (torch.tensor(vn, device=dev), torch.tensor(vt, device=dev))


def evaluate():
    ex.eval(); cl.eval(); rm.eval()
    res = dict(n=0, mse=0.0, jerr=0.0, jerr_slow=0.0, n_slow=0, acc=0.0, rem_mae=0.0)
    with torch.no_grad():
        for i in range(0, len(vn), 16384):
            idx = (VIDX[0][i:i + 16384], VIDX[1][i:i + 16384])
            s = sample(VA, len(idx[0]), noise=False, idx=idx)
            yn = (s['y'] - out_mu[s['g']]) / out_sd[s['g']]
            p = ex(s['xe'])
            res['mse'] += float(((p - yn) ** 2).mean(1).sum())
            pred = (p * out_sd[s['g']] + out_mu[s['g']]).reshape(-1, CH, 16) + s['q'][:, None]
            e = (pred - s['lab'])[..., ARM_MASK.bool()].abs().amax((1, 2))
            res['jerr'] += float(e.sum())
            sl = SLOW[s['g']]
            res['jerr_slow'] += float(e[sl].sum())
            res['n_slow'] += int(sl.sum())
            res['acc'] += float((cl(s['xc']).argmax(1) == s['gc']).float().sum())
            res['rem_mae'] += float((rm(s['xr'])[:, 0] - s['yr']).abs().sum() * C.REM_CAP)
            res['n'] += len(idx[0])
    n = res.pop('n')
    ns = max(res.pop('n_slow'), 1)
    out = dict(val_nmse=res['mse'] / n, val_max_joint_err_rad=res['jerr'] / n, val_max_joint_err_slow_rad=res['jerr_slow'] / ns,
               val_cls_acc=res['acc'] / n, val_rem_mae_rows=res['rem_mae'] / n)
    ex.train(); cl.train(); rm.train()
    return out


log = (OUT / 'train_log.jsonl').open('w')
t0 = time.time()
best = None
for step in range(a.steps + 1):
    s = sample(TR, a.batch)
    yn = (s['y'] - out_mu[s['g']]) / out_sd[s['g']]
    le = ((ex(s['xe']) - yn) ** 2).mean()
    lc = nn.functional.cross_entropy(cl(s['xc']), s['gc'])
    lr_ = (rm(s['xr'])[:, 0] - s['yr']).abs().mean()
    loss = le + 0.1 * lc + 0.5 * lr_
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    if step % 2000 == 0 or step == a.steps:
        ev = evaluate()
        rec = dict(step=step, loss_exec=float(le), loss_cls=float(lc), loss_rem=float(lr_), lr=sched.get_last_lr()[0],
                   s=round(time.time() - t0, 1), **ev)
        log.write(json.dumps(rec) + '\n')
        log.flush()
        print(json.dumps(rec), flush=True)

ev = evaluate()
dm = dur_med.cpu().double().numpy()
shas = dict(
    executor=ex.export(OUT / f'exec_{V}.npz', dict(out_mu=out_mu.cpu().double().numpy(), out_sd=out_sd.cpu().double().numpy(), dur_med=dm)),
    selector_cls=cl.export(OUT / f'selcls_{V}.npz', dict(dur_med=dm)),
    selector_rem=rm.export(OUT / f'selrem_{V}.npz', dict(dur_med=dm)))
card = dict(variant=V, tag=a.tag, args=vars(a), final_val=ev, sha256=shas, train_seconds=round(time.time() - t0, 1),
            n_params=dict(executor=sum(p.numel() for p in ex.parameters()), cls=sum(p.numel() for p in cl.parameters()),
                          rem=sum(p.numel() for p in rm.parameters())),
            data_meta=json.loads((Path(a.data) / f'data_{V}_meta.json').read_text()))
(OUT / f'card_{V}.json').write_text(json.dumps(card, indent=1))
print('TRAIN_DONE', V, json.dumps(ev), flush=True)
