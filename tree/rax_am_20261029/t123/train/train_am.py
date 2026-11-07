"""RAX-AM Task1-3 trainer: learned skill selector + learned skill executor (one model family for all six variants;
variant id is an input). torch for training (Aliyun GPU3 or CPU), weights exported to numpy npz for the delivered policy.

Selector  (MLP, 2 heads): input am_core.selector_features (variant, completed releases, the decoder's current skill and
          rows spent in it, observed joints / gripper widths, own last command and own command 16 rows earlier, tool point
          of the current op's arm relative to the perceived source block / destination goal). Heads: skill of the current
          row (10 classes, labels = demo sim/task_phase) and arm of the next op to run (left / back / none).
          Decision-lag augmentation: for rows <= 15 rows after a skill boundary, half the samples carry the decoder state
          of the previous skill (the inference decoder decides once per 16-row chunk), so 'switch now' is learned.
Executor  (MLP): input am_core.exec_features (variant, op, arm, skill, rows in skill, own last command of the working arm,
          perceived source offset, landing shift, tool point in the source-block / goal frames). Output: the next 16 rows
          of the working arm's 8 command columns as deltas to the last command (normalised). Noise injection on the last
          command (35 % none, 45 % sd 4 mrad, 20 % sd 15 mrad; gripper sd 2 mm) with the target pulled back onto the
          demonstrated rows over the chunk (cosine), and skill-boundary lag augmentation (late switch / early ts).
usage: python -I -B train_am.py DATA_DIR OUT_DIR [--device cuda] [--epochs-exec 30] [--epochs-sel 12] [--seed 0]
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'bundle_src'))
import am_core as C  # noqa: E402

RAMP = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, C.H + 1) / C.H)


def load_split(data, split):
    out = []
    for vi, v in enumerate(C.VARIANTS):
        z = dict(np.load(Path(data) / f'{split}_{v}.npz'))
        z['var'] = np.full(len(z['cmd']), vi)
        out.append(z)
    return out


def stats_from(parts):
    cmd = np.concatenate([p['cmd'] for p in parts]).astype(np.float64)
    q = np.concatenate([p['q'] for p in parts]).astype(np.float64)
    jc = np.r_[0:7, 8:15]
    st = dict(last8_mu=np.stack([cmd[:, 0:8].mean(0), cmd[:, 8:16].mean(0)]),
              last8_sd=np.stack([cmd[:, 0:8].std(0), cmd[:, 8:16].std(0)]) + 1e-3,
              q14_mu=q[:, jc].mean(0), q14_sd=q[:, jc].std(0) + 1e-3, c16_mu=cmd.mean(0), c16_sd=cmd.std(0) + 1e-3)
    return st


def traj_bounds(p):
    """Per row: start / end (exclusive) row of its trajectory."""
    s = np.zeros(len(p['cmd']), int)
    e = np.zeros(len(p['cmd']), int)
    for a, T in p['traj']:
        s[a:a + T], e[a:a + T] = a, a + T
    return s, e


def exec_samples(parts, st, rng, stride=3, noise=True):
    X, Y, meta = [], [], []
    for p in parts:
        n = len(p['cmd'])
        s, e = traj_bounds(p)
        t = p['t']
        idx = np.where((p['skill'] < C.N_EXEC_SKILL) & p['valid'] & (t >= 1) & (t % stride == 0))[0]
        cmd = p['cmd'].astype(np.float64)
        arm = p['arm_cur'][idx].copy()
        skill = p['skill'][idx].copy()
        ts = p['ts'][idx].copy()
        src = idx.copy()  # row whose op conditioning is used
        if noise:  # skill-boundary lag augmentation
            b = idx - p['ts'][idx]
            near = (p['ts'][idx] < C.H) & (b - 1 >= s[idx])
            u = rng.random(len(idx))
            late = near & (u < 1 / 3) & (p['skill'][np.maximum(b - 1, 0)] < C.N_EXEC_SKILL)
            pb = np.maximum(b - 1, 0)
            skill[late] = p['skill'][pb[late]]
            ts[late] = p['ts'][pb[late]] + 1 + p['ts'][idx[late]]
            src[late] = pb[late]
            arm[late] = p['arm_cur'][pb[late]]
            early = near & (u >= 1 / 3) & (u < 2 / 3)
            ts[early] = (rng.random(early.sum()) * (p['ts'][idx[early]] + 1)).astype(int)
        cols = np.where(arm[:, None] == 0, np.arange(8)[None], np.arange(8, 16)[None])
        last8 = np.take_along_axis(cmd[idx - 1], cols, 1)
        fut = np.minimum(idx[:, None] + np.arange(C.H)[None], e[idx][:, None] - 1)
        tgt = np.take_along_axis(cmd[fut], np.repeat(cols[:, None, :], C.H, 1), 2)  # [n,16,8]
        delta = tgt - last8[:, None, :]
        if noise:
            u = rng.random(len(idx))
            sd = np.where(u < 0.35, 0.0, np.where(u < 0.8, 0.004, 0.015))
            pert = rng.normal(size=(len(idx), 8)) * sd[:, None]
            pert[:, 7] = rng.normal(size=len(idx)) * np.where(sd > 0, 0.002, 0.0)
            last8 = last8 + pert
            delta = delta - pert[:, None, :] * RAMP[None, :, None]
        k = p['k_cur'][src]
        x = C.exec_features(p['var'][idx], k, arm, skill, ts, last8, p['csrc'][src].astype(np.float64),
                            p['cdst'][src].astype(np.float64), p['ref'][src].astype(np.float64),
                            p['goal'][src].astype(np.float64), st)
        X.append(x.astype(np.float32))
        Y.append(delta.reshape(len(idx), -1).astype(np.float32))
        meta.append(np.c_[p['var'][idx], skill, arm, p['copy'][idx]])
    return np.concatenate(X), np.concatenate(Y), np.concatenate(meta)


def sel_samples(parts, st, rng, stride=2, lag=True):
    X, Ys, Ya, meta = [], [], [], []
    for p in parts:
        s, e = traj_bounds(p)
        t = p['t']
        idx = np.where(p['valid'] & (t >= 1) & (t % stride == 0))[0]
        prow = idx - 1  # decoder state = state after the previous row
        prev_skill = p['skill'][prow].copy()
        ts_prev = p['ts'][prow] + 1
        if lag:
            b = idx - p['ts'][idx]
            near = (p['ts'][idx] < C.H) & (b - 1 >= s[idx]) & (rng.random(len(idx)) < 0.5)
            pb = np.maximum(b - 1, 0)
            prow = np.where(near, pb, prow)
            prev_skill = np.where(near, p['skill'][pb], prev_skill)
            ts_prev = np.where(near, p['ts'][pb] + 1 + p['ts'][idx], ts_prev)
        cmd = p['cmd'].astype(np.float64)
        q16 = p['q'][idx].astype(np.float64)
        q16[:, [7, 15]] += rng.normal(size=(len(idx), 2)) * 0.0005
        prev16 = cmd[np.maximum(idx - 1 - C.H, s[idx])]
        x = C.selector_features(p['var'][idx], p['n_rel'][prow], prev_skill, ts_prev, q16, cmd[idx - 1], prev16,
                                p['arm_cur'][prow], p['csrc'][prow].astype(np.float64), p['cdst'][prow].astype(np.float64),
                                p['ref'][prow].astype(np.float64), p['goal'][prow].astype(np.float64), st)
        X.append(x.astype(np.float32))
        Ys.append(p['skill'][idx])
        Ya.append(p['arm_next'][idx])
        meta.append(np.c_[p['var'][idx], prev_skill])
    return np.concatenate(X), np.concatenate(Ys), np.concatenate(Ya), np.concatenate(meta)


def mlp(din, hidden, dout):
    layers, d = [], din
    for h in hidden:
        layers += [torch.nn.Linear(d, h), torch.nn.SiLU()]
        d = h
    layers.append(torch.nn.Linear(d, dout))
    return torch.nn.Sequential(*layers)


def export(net, path, x_mu, x_sd, meta, y_mu=None, y_sd=None):
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    d = dict(n_layers=np.array(len(lin)), x_mu=x_mu, x_sd=x_sd, meta=np.array(json.dumps(meta)))
    for i, m in enumerate(lin):
        d[f'W{i}'] = m.weight.detach().cpu().numpy().T.astype(np.float32)
        d[f'b{i}'] = m.bias.detach().cpu().numpy().astype(np.float32)
    if y_mu is not None:
        d['y_mu'], d['y_sd'] = y_mu, y_sd
    np.savez(path, **d)
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train_loop(net, loss_fn, tensors, epochs, bs, lr, dev, log, name):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    n = len(tensors[0])
    steps = epochs * (n // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    g = torch.Generator(device='cpu').manual_seed(1)
    step = 0
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g).to(dev)
        tot, cnt = 0.0, 0
        net.train()
        for i in range(0, n - bs + 1, bs):
            b = perm[i:i + bs]
            loss = loss_fn(net, *[t[b] for t in tensors])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sch.step()
            step += 1
            tot += float(loss)
            cnt += 1
        log(f'{name} epoch {ep + 1}/{epochs} loss {tot / max(cnt, 1):.5f}')
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('out')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--epochs-exec', type=int, default=30)
    ap.add_argument('--epochs-sel', type=int, default=12)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--hidden-exec', default='1024,1024,1024,512')
    ap.add_argument('--hidden-sel', default='512,512,256')
    ap.add_argument('--only', default='sel,exec')
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.use_deterministic_algorithms(False)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = (out / 'train.log').open('a')

    def log(m):
        line = f'{time.strftime("%H:%M:%S", time.gmtime())}Z {m}'
        print(line, flush=True)
        logf.write(line + '\n')
        logf.flush()
    dev = torch.device(a.device)
    parts = load_split(a.data, 'train')
    st = stats_from(parts)
    np.savez(out / 'stats.npz', **st)
    data_sha = {f.name: json.loads(f.read_text())['sha256'] for f in sorted(Path(a.data).glob('train_*.json'))}
    log(f'loaded {sum(len(p["cmd"]) for p in parts)} rows; device {dev}')
    rng = np.random.default_rng(a.seed)
    manifest = dict(data_sha256=data_sha, args=vars(a))
    if 'sel' in a.only:
        X, Ys, Ya, _ = sel_samples(parts, st, rng)
        log(f'selector samples {X.shape}; skill counts {np.bincount(Ys, minlength=C.N_SKILL).tolist()}')
        mu, sd = X.mean(0), X.std(0) + 1e-3
        Xt = torch.tensor((X - mu) / sd, device=dev)
        net = mlp(X.shape[1], [int(h) for h in a.hidden_sel.split(',')], C.N_SKILL + 3).to(dev)
        ce = torch.nn.CrossEntropyLoss()

        def lf(nt, x, ys, ya):
            o = nt(x)
            return ce(o[:, :C.N_SKILL], ys) + 0.5 * ce(o[:, C.N_SKILL:], ya)
        net = train_loop(net, lf, [Xt, torch.tensor(Ys, device=dev), torch.tensor(Ya, device=dev)], a.epochs_sel, 4096,
                         2e-3, dev, log, 'sel')
        net.eval()
        with torch.no_grad():
            o = torch.cat([net(Xt[i:i + 65536]) for i in range(0, len(Xt), 65536)]).cpu().numpy()
        acc = float((o[:, :C.N_SKILL].argmax(1) == Ys).mean())
        acca = float((o[:, C.N_SKILL:].argmax(1) == Ya).mean())
        manifest['selector'] = dict(sha256=export(net.cpu(), out / 'selector.npz', mu, sd, dict(
            kind='selector', features=X.shape[1], heads=dict(skill=C.N_SKILL, arm_next=3), skills=C.SKILLS)),
            train_acc_skill=acc, train_acc_arm=acca, n=int(len(X)))
        log(f'selector train acc skill {acc:.4f} arm {acca:.4f}')
        del Xt, X
    if 'exec' in a.only:
        X, Y, meta = exec_samples(parts, st, rng)
        log(f'executor samples {X.shape} -> {Y.shape}')
        mu, sd = X.mean(0), X.std(0) + 1e-3
        y_mu, y_sd = Y.mean(0), Y.std(0) + 1e-5
        Xt = torch.tensor((X - mu) / sd, device=dev)
        Yt = torch.tensor((Y - y_mu) / y_sd, device=dev)
        net = mlp(X.shape[1], [int(h) for h in a.hidden_exec.split(',')], Y.shape[1]).to(dev)

        def lf(nt, x, y):
            return torch.nn.functional.mse_loss(nt(x), y)
        net = train_loop(net, lf, [Xt, Yt], a.epochs_exec, 4096, 1e-3, dev, log, 'exec')
        manifest['executor'] = dict(sha256=export(net.cpu(), out / 'executor.npz', mu, sd, dict(
            kind='executor', features=X.shape[1], rows=C.H, cols=8), y_mu=y_mu, y_sd=y_sd), n=int(len(X)))
    old = json.loads((out / 'manifest.json').read_text()) if (out / 'manifest.json').exists() else {}
    old.update(manifest)
    old['stats_sha256'] = hashlib.sha256((out / 'stats.npz').read_bytes()).hexdigest()
    (out / 'manifest.json').write_text(json.dumps(old, indent=1))
    log('TRAIN_DONE ' + json.dumps({k: v.get('sha256') for k, v in old.items() if isinstance(v, dict) and 'sha256' in v}))


if __name__ == '__main__':
    main()
