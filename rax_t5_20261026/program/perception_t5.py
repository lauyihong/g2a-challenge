"""Task5 additions to the RGB perception (part of the delivered program; numpy only; perception.py itself is the
unchanged rax-t4 module).

GroupFit = perception.LayerFit with bilinear (sub-pixel) sampling of the image gradient in the score, and two search
modes:
  fit_xy       : translation only (yaw fixed at the reference): the destination tower. In every SimData train demo the
                 destination tower is the template's moved rigidly by a pure translation (|yaw| <= 0.007 deg, range
                 +-3 mm = the layout's tower_jitter_m), and the official pose cases never move it (task-prompts.md:
                 "destination channel walls, roofs, and insertion goals retain their original positions").
  fit_xyyaw    : (dx, dy, dyaw) about the group centroid: a source block (official pose cases move it).
Inputs: the two static camera images of an official observation only.
"""
import numpy as np

from perception import LayerFit, gradients


def _bilinear(g, u, v):
    H, W = g.shape
    u = np.clip(u, 0, W - 1.001)
    v = np.clip(v, 0, H - 1.001)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = u - u0, v - v0
    return (1 - a) * (1 - b) * g[v0, u0] + a * (1 - b) * g[v0, u0 + 1] + (1 - a) * b * g[v0 + 1, u0] + a * b * g[v0 + 1, u0 + 1]


class GroupFit(LayerFit):
    def _score(self, grads, hyps):
        total = np.zeros(len(hyps))
        for (cam, P, D), (gx, gy, mag) in zip(self.samples, grads):
            c, s = np.cos(hyps[:, 2]), np.sin(hyps[:, 2])
            rel = P[None, :, :2] - self.pivot
            x = c[:, None] * rel[..., 0] - s[:, None] * rel[..., 1] + self.pivot[0] + hyps[:, None, 0]
            y = s[:, None] * rel[..., 0] + c[:, None] * rel[..., 1] + self.pivot[1] + hyps[:, None, 1]
            Pw = np.stack([x, y, np.broadcast_to(P[None, :, 2], x.shape)], -1)
            dx = c[:, None] * D[None, :, 0] - s[:, None] * D[None, :, 1]
            dy = s[:, None] * D[None, :, 0] + c[:, None] * D[None, :, 1]
            Dw = np.stack([dx, dy, np.broadcast_to(D[None, :, 2], dx.shape)], -1)
            uv, z = cam.project(Pw)
            uv2, _ = cam.project(Pw + 0.002 * Dw)
            t = uv2 - uv
            t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-9)
            nrm = np.stack([-t[..., 1], t[..., 0]], -1)
            u, v = uv[..., 0], uv[..., 1]
            ok = (z > 0.05) & (u >= 0) & (u < cam.W - 1) & (v >= 0) & (v < cam.H - 1)
            gxx, gyy, mm = _bilinear(gx, u, v), _bilinear(gy, u, v), _bilinear(mag, u, v)
            align = np.abs(gxx * nrm[..., 0] + gyy * nrm[..., 1]) / np.maximum(np.hypot(gxx, gyy), 1e-6)
            total += np.where(ok, mm * align, 0.0).sum(1) / max(1, P.shape[0])
        return total / len(self.samples)

    def _search(self, grads, stages, yaw):
        best = np.zeros(3)
        coarse = None
        for step_xy, step_yaw, rxy, ryaw in stages:
            g = np.arange(-rxy, rxy + 1e-9, step_xy) / 1000
            gyaw = np.radians(np.arange(-ryaw, ryaw + 1e-9, step_yaw)) if yaw else np.zeros(1)
            H = np.stack(np.meshgrid(g, g, gyaw, indexing='ij'), -1).reshape(-1, 3) + best
            sc = np.concatenate([self._score(grads, H[i:i + 1500]) for i in range(0, len(H), 1500)])
            i = int(np.argmax(sc))
            if coarse is None:
                srt = np.sort(sc)
                coarse = dict(score=float(sc[i]), second=float(srt[-2]), median=float(np.median(sc)))
            best = H[i]
        final = float(self._score(grads, best[None])[0])
        return dict(dx=float(best[0]), dy=float(best[1]), dyaw=float(best[2]), score=final, coarse=coarse,
                    n_points=[int(P.shape[0]) for _, P, _ in self.samples])

    def fit_xy(self, images, xy_mm=6.0):
        grads = [gradients(images[cam.name]) for cam, _, _ in self.samples]
        return self._search(grads, ((1.0, 1.0, xy_mm, 0.0), (0.25, 1.0, 1.5, 0.0), (0.05, 1.0, 0.4, 0.0)), yaw=False)

    def fit_xyyaw(self, images, xy_mm=22.0, yaw_deg=12.0):
        grads = [gradients(images[cam.name]) for cam, _, _ in self.samples]
        return self._search(grads, ((2.0, 1.0, xy_mm, yaw_deg), (0.5, 0.25, 2.5, 1.5), (0.1, 0.05, 0.6, 0.3)), yaw=True)
