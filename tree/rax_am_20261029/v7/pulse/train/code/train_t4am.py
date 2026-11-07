"""RAX-AM Task4 training (Aliyun GPU3 or CPU): learned skill executor + learned skill selector, one pair per variant.

Executor: MLP(features) -> next 16 rows of joint16 commands as deltas from the measured q16 (normalised per column).
Selector: MLP(features) -> (a) boundary class: 0 = current skill continues through the next chunk, i = the next skill
starts at row t+i (1..16); (b) next skill id. Both see the same feature vector (t4am_feat.features).
Robustness: the measured-q input gets random noise (DART-style) and the executor target is recomputed against the
noisy q, so the model learns to steer back to the demonstrated (or retargeted) command path.
Deterministic: fixed seeds, torch deterministic algorithms. Exports numpy npz (W*, b*, normalisers) + sha256.
usage: python train_t4am.py DATA_DIR/<variant> OUT_DIR [--steps 40000] [--device cuda:0]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from t4am_feat import CHUNK, D_IN, N_BOUND, N_NEXT, features  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def mlp(i, h, o, n):
    L = []
    d = i
    for _ in range(n):
        L += [nn.Linear(d, h), nn.SiLU()]
        d = h
    L.append(nn.Linear(d, o))
    return nn.Sequential(*L)


def export(model, path, **extra):
    lin = [m for m in model if isinstance(m, nn.Linear)]
    arrs = {}
    for i, m in enumerate(lin):
        arrs[f'W{i}'] = m.weight.detach().cpu().numpy().astype(np.float32)
        arrs[f'b{i}'] = m.bias.detach().cpu().numpy().astype(np.float32)
    arrs.update({k: np.asarray(v, np.float32) for k, v in extra.items()})
    np.savez(path, **arrs)
    return sha(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('out')
    ap.add_argument('--steps', type=int, default=40000)
    ap.add_argument('--sel-steps', type=int, default=20000)
    ap.add_argument('--batch', type=int, default=4096)
    ap.add_argument('--hidden', type=int, default=1024)
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--noise', type=float, default=0.012, help='max std (rad) of the measured-q noise')
    ap.add_argument('--demo-frac', type=float, default=0.4)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True)
    dev = torch.device(args.device)
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(data / 'train.npz')
    D = {k: z[k] for k in z.files}
    N = len(D['cmd'])
    demo = D['aug'] == 0
    q_mean = D['qin'][demo].mean(0)
    q_std = np.maximum(D['qin'][demo].std(0), 1e-3)
    # static part of the features (q part recomputed per batch with noise)
    F = features(np.tile(q_mean, (N, 1)), D['skill'], D['k'], D['progress'], D['offset'], q_mean, q_std)
    Fs = torch.tensor(F[:, 16:], device=dev)
    qin = torch.tensor(D['qin'], dtype=torch.float32, device=dev)
    cmd = torch.tensor(D['cmd'], dtype=torch.float32, device=dev)
    ep_end = torch.tensor(D['ep_end'], device=dev)
    qm, qs = torch.tensor(q_mean, dtype=torch.float32, device=dev), torch.tensor(q_std, dtype=torch.float32, device=dev)
    ar = torch.arange(CHUNK, device=dev)
    # target scale (no noise)
    idx_all = np.nonzero(D['sample'])[0]
    sub = idx_all[:: max(1, len(idx_all) // 200000)]
    w = np.minimum(sub[:, None] + np.arange(CHUNK)[None], D['ep_end'][sub, None] - 1)
    Y0 = D['cmd'][w] - D['qin'][sub, None]
    y_scale = np.maximum(Y0.reshape(len(sub), -1).std(0), 0.005)
    ys = torch.tensor(y_scale, dtype=torch.float32, device=dev)
    samp_demo = torch.tensor(np.nonzero(D['sample'] & demo)[0], device=dev)
    samp_aug = torch.tensor(np.nonzero(D['sample'] & ~demo)[0], device=dev)
    jmask = torch.ones(16, device=dev)
    jmask[[7, 15]] = 0.08  # gripper widths: smaller noise (m)
    g = torch.Generator(device=dev)
    g.manual_seed(args.seed)

    def batch(B):
        nd = int(B * args.demo_frac) if len(samp_aug) else B
        i1 = samp_demo[torch.randint(len(samp_demo), (nd,), device=dev, generator=g)]
        parts = [i1]
        if B - nd:
            parts.append(samp_aug[torch.randint(len(samp_aug), (B - nd,), device=dev, generator=g)])
        i = torch.cat(parts)
        sc = torch.rand(B, 1, device=dev, generator=g) * args.noise
        sc = torch.where(torch.rand(B, 1, device=dev, generator=g) < 0.3, torch.zeros_like(sc), sc)
        q = qin[i] + torch.randn(B, 16, device=dev, generator=g) * sc * jmask
        x = torch.cat([(q - qm) / qs, Fs[i]], 1)
        wi = torch.minimum(i[:, None] + ar[None], ep_end[i, None] - 1)
        y = (cmd[wi] - q[:, None]).reshape(B, -1) / ys
        return i, x, y

    log = []
    # ---------------- executor
    ex = mlp(D_IN, args.hidden, CHUNK * 16, args.layers).to(dev)
    opt = torch.optim.AdamW(ex.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=args.steps, pct_start=0.05)
    t0 = time.time()
    for s in range(args.steps):
        _, x, y = batch(args.batch)
        loss = ((ex(x) - y) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if s % 2000 == 0 or s == args.steps - 1:
            print(f'exec step {s} loss {loss.item():.5f} t {time.time() - t0:.0f}s', flush=True)
            log.append(dict(model='executor', step=s, loss=loss.item()))
    ex.eval()
    ex_sha = export(ex, out / 'executor.npz', q_mean=q_mean, q_std=q_std, y_scale=y_scale)
    # ---------------- selector
    bound = torch.tensor(D['bound'], device=dev)
    nxt = torch.tensor(D['next'], device=dev)
    se = mlp(D_IN, 512, N_BOUND + N_NEXT, 3).to(dev)
    opt = torch.optim.AdamW(se.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=args.sel_steps, pct_start=0.05)
    ce = nn.CrossEntropyLoss(reduction='none')
    for s in range(args.sel_steps):
        i, x, _ = batch(args.batch)
        o = se(x)
        lb = ce(o[:, :N_BOUND], bound[i]).mean()
        m = (bound[i] > 0).float()
        ln = (ce(o[:, N_BOUND:], nxt[i]) * m).sum() / m.sum().clamp(min=1)
        loss = lb + ln
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if s % 2000 == 0 or s == args.sel_steps - 1:
            print(f'sel step {s} loss_b {lb.item():.4f} loss_n {ln.item():.4f}', flush=True)
            log.append(dict(model='selector', step=s, loss_bound=lb.item(), loss_next=ln.item()))
    se.eval()
    se_sha = export(se, out / 'selector.npz', q_mean=q_mean, q_std=q_std)
    info = dict(data=str(data), train_npz_sha256=sha(data / 'train.npz'), args=vars(args),
                executor=dict(sha256=ex_sha, params=sum(p.numel() for p in ex.parameters()),
                              arch=f'MLP {D_IN}-{args.hidden}x{args.layers}-{CHUNK * 16} SiLU'),
                selector=dict(sha256=se_sha, params=sum(p.numel() for p in se.parameters()),
                              arch=f'MLP {D_IN}-512x3-{N_BOUND}+{N_NEXT} SiLU'),
                rows=int(N), demo_rows=int(demo.sum()), log=log, wall_s=time.time() - t0)
    (out / 'train_info.json').write_text(json.dumps(info, indent=1, default=float))
    print('DONE', json.dumps({k: info[k] for k in ('executor', 'selector')}), flush=True)


if __name__ == '__main__':
    main()
