"""RGB-only tower perception for Task4 (part of the delivered program; numpy only).

Model-based edge alignment (RAX rgb-only object-localization: measure with a calibrated camera and a known object,
never a constant): the remaining blocks of the current top layer are a rigid group whose nominal poses come from the
program's plan (SimData). A hypothesis (dx, dy, dyaw) moves the group rigidly about its XY centroid; its visible box
edges are projected into the two static cameras (camera.py, fixed official calibration) and scored against the image
gradient: orientation-aware, normalised per image so that a global intensity / colour-temperature change does not
change the score. Coarse grid, then a local refinement. Inputs: official observation images only.

Constants (registered in constants.py): search ranges cover the official pose cases (assembly +-15 mm / 10 deg,
layers +-8 mm / 5 deg, combined +-10 mm / 8 deg) with margin.
"""
import numpy as np

from camera import Camera
from geom import CORNER_SIGNS, HALF, qmat

STATIC = ('left_back_camera', 'right_front_camera')
FACES = {  # face -> (corner indices, outward normal in block frame); corner index bits: x, y, z sign (geom.CORNER_SIGNS)
    '+x': ((1, 3, 7, 5), (1, 0, 0)), '-x': ((0, 2, 6, 4), (-1, 0, 0)),
    '+y': ((2, 3, 7, 6), (0, 1, 0)), '-y': ((0, 1, 5, 4), (0, -1, 0)),
    '+z': ((4, 5, 7, 6), (0, 0, 1)), '-z': ((0, 1, 3, 2), (0, 0, -1)),
}
EDGE_FACES = {}
for _f, (_c, _n) in FACES.items():
    for _i in range(4):
        _e = tuple(sorted((_c[_i], _c[(_i + 1) % 4])))
        EDGE_FACES.setdefault(_e, []).append(_f)


def gradients(img):
    """uint8 [H, W, 3] -> (gx, gy, mag) of the luminance with a 3x3 Sobel, normalised by the 99th percentile."""
    g = img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    p = np.pad(g, 1, mode='edge')
    gx = (p[1:-1, 2:] - p[1:-1, :-2]) * 2 + (p[:-2, 2:] - p[:-2, :-2]) + (p[2:, 2:] - p[2:, :-2])
    gy = (p[2:, 1:-1] - p[:-2, 1:-1]) * 2 + (p[2:, :-2] - p[:-2, :-2]) + (p[2:, 2:] - p[:-2, 2:])
    mag = np.hypot(gx, gy)
    ref = max(float(np.percentile(mag, 99.0)), 1e-3)
    return gx / ref, gy / ref, np.minimum(mag / ref, 1.0)


def visible_edges(poses, cam_c, occluders=()):
    """Visible box edges of a group of blocks: an edge counts if one of its two faces faces the camera and that face is
    not pressed against another block of the group or an occluder (centre within 3 mm of the other block's box)."""
    out = []
    allb = list(poses) + list(occluders)
    for bi, pose in enumerate(poses):
        R = qmat(pose[3:])
        C = pose[:3] + (CORNER_SIGNS * HALF) @ R.T
        vis = {}
        for f, (ci, n) in FACES.items():
            nw = R @ np.array(n, float)
            fc = C[list(ci)].mean(0)
            facing = float(nw @ (cam_c - fc)) > 0
            buried = False
            for bj, other in enumerate(allb):
                if bj == bi:
                    continue
                Ro = qmat(other[3:])
                loc = (fc - other[:3]) @ Ro
                if np.all(np.abs(loc) <= HALF + 0.003):
                    buried = True
                    break
            vis[f] = facing and not buried
        for (a, b), fs in EDGE_FACES.items():
            if any(vis[f] for f in fs):
                out.append((C[a], C[b]))
    return out


def sample_edges(edges, step=0.006, trim=0.004):
    pts, dirs = [], []
    for a, b in edges:
        L = np.linalg.norm(b - a)
        n = max(2, int((L - 2 * trim) / step))
        s = trim / L + (np.arange(n) + 0.5) / n * (1 - 2 * trim / L)
        pts.append(a + (b - a) * s[:, None])
        dirs.append(np.repeat(((b - a) / L)[None], n, 0))
    return np.concatenate(pts), np.concatenate(dirs)


class LayerFit:
    """Fit (dx, dy, dyaw) of a rigid group of blocks (nominal poses [m, 7]) to the two static camera images."""

    def __init__(self, nominal, occluders=(), pivot=None):
        self.nominal = np.asarray(nominal, float)
        self.pivot = self.nominal[:, :2].mean(0) if pivot is None else np.asarray(pivot, float)
        self.cams = [Camera.static(n) for n in STATIC]
        self.samples = []
        for cam in self.cams:
            P, D = sample_edges(visible_edges(self.nominal, cam.c, occluders))
            self.samples.append((cam, P, D))

    def _score(self, grads, hyps):
        """hyps [K, 3] (dx, dy, dyaw rad) -> mean orientation-weighted gradient score [K]."""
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
            u = np.round(uv[..., 0]).astype(int)
            v = np.round(uv[..., 1]).astype(int)
            ok = (z > 0.05) & (u >= 0) & (u < cam.W) & (v >= 0) & (v < cam.H)
            u, v = np.clip(u, 0, cam.W - 1), np.clip(v, 0, cam.H - 1)
            gxx, gyy, mm = gx[v, u], gy[v, u], mag[v, u]
            align = np.abs(gxx * nrm[..., 0] + gyy * nrm[..., 1]) / np.maximum(np.hypot(gxx, gyy), 1e-6)
            sc = np.where(ok, mm * align, 0.0)
            total += sc.sum(1) / max(1, P.shape[0])
        return total / len(self.samples)

    def fit(self, images, xy_mm=22.0, yaw_deg=12.0):
        grads = [gradients(images[cam.name]) for cam, _, _ in self.samples]
        best = None
        for step_xy, step_yaw, rxy, ryaw in ((2.0, 1.0, xy_mm, yaw_deg), (0.5, 0.25, 2.5, 1.5), (0.2, 0.1, 0.6, 0.3)):
            c = np.zeros(3) if best is None else best
            gx = np.arange(-rxy, rxy + 1e-9, step_xy) / 1000
            gyaw = np.radians(np.arange(-ryaw, ryaw + 1e-9, step_yaw))
            H = np.stack(np.meshgrid(gx, gx, gyaw, indexing='ij'), -1).reshape(-1, 3) + c
            scores = np.concatenate([self._score(grads, H[i:i + 1500]) for i in range(0, len(H), 1500)])
            i = int(np.argmax(scores))
            best = H[i]
            if best is not None and step_xy == 2.0:
                coarse = dict(score=float(scores[i]), second=float(np.sort(scores)[-2]), median=float(np.median(scores)))
        final = float(self._score(grads, best[None])[0])
        return dict(dx=float(best[0]), dy=float(best[1]), dyaw=float(best[2]), score=final, coarse=coarse,
                    n_points=[int(P.shape[0]) for _, P, _ in self.samples])

    def poses(self, d):
        """Nominal poses moved by a fit result."""
        c, s = np.cos(d['dyaw']), np.sin(d['dyaw'])
        Rz = np.array([[c, -s], [s, c]])
        out = self.nominal.copy()
        out[:, :2] = (self.nominal[:, :2] - self.pivot) @ Rz.T + self.pivot + np.array([d['dx'], d['dy']])
        q = np.array([0, 0, np.sin(d['dyaw'] / 2), np.cos(d['dyaw'] / 2)])
        for i in range(len(out)):
            x1, y1, z1, w1 = q
            x2, y2, z2, w2 = self.nominal[i, 3:]
            out[i, 3:] = [w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                          w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2]
        return out


def presence(images, pose, occluders=()):
    """Edge support of one block at a given pose (two static cameras): mean orientation-weighted gradient on its visible
    edges (diagnostic only: after a push the neighbours and the layer below keep edges on the same lines)."""
    f = LayerFit(np.asarray(pose, float)[None], occluders=occluders)
    grads = [gradients(images[cam.name]) for cam, _, _ in f.samples]
    return float(f._score(grads, np.zeros((1, 3)))[0])


def _lum(img):
    return img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def _bilinear(g, uv):
    H, W = g.shape
    u = np.clip(uv[..., 0], 0, W - 1.001)
    v = np.clip(uv[..., 1], 0, H - 1.001)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = u - u0, v - v0
    return ((1 - a) * (1 - b) * g[v0, u0] + a * (1 - b) * g[v0, u0 + 1] + (1 - a) * b * g[v0 + 1, u0] + a * b * g[v0 + 1, u0 + 1])


def top_face_points(pose, nx=31, ny=9, margin=0.006):
    R = qmat(pose[3:])
    xs = np.linspace(-HALF[0] + margin, HALF[0] - margin, nx)
    ys = np.linspace(-HALF[1] + margin, HALF[1] - margin, ny)
    L = np.stack(np.meshgrid(xs, ys, indexing='ij'), -1).reshape(-1, 2)
    L = np.concatenate([L, np.full((len(L), 1), HALF[2])], 1)
    return pose[:3] + L @ R.T


def lean_track(images0, images1, pose, direction, edge_dist, a_values, pitch_values, lat_values=(0.0,)):
    """Look for the target leaning over the far edge of its support after a push: hypotheses where the block's bottom
    touches the support edge line (at distance edge_dist along `direction` from the block's pre-push centre, at the
    block's pre-push bottom height), its back end a (m) behind that line, pitched front-down by p (rad), shifted
    laterally by l (m). The top-face texture of images0 (block at pose) is projected at each hypothesis into images1;
    returns the best NCC over hypotheses and the two static cameras, and the best hypothesis."""
    pose = np.asarray(pose, float)
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    up = np.array([0.0, 0.0, 1.0])
    lat = np.cross(up, d)
    P0 = top_face_points(pose)
    rel = P0 - pose[:3]
    xl = rel @ d                      # along the push direction, block centre = 0
    yl = rel @ lat
    zl = rel @ up                     # top face: ~ +HALF[2]
    bottom = pose[2] - HALF[2]
    edge = pose[:3] + edge_dist * d
    edge[2] = bottom
    best, arg = -1.0, None
    cams = [Camera.static(n) for n in STATIC]
    feats = []
    for cam in cams:
        g0, g1 = _lum(images0[cam.name]), _lum(images1[cam.name])
        uv0, z0 = cam.project(P0)
        ok0 = (z0 > 0.05) & (uv0[:, 0] > 1) & (uv0[:, 0] < cam.W - 2) & (uv0[:, 1] > 1) & (uv0[:, 1] < cam.H - 2)
        feats.append((cam, g1, _bilinear(g0, uv0), ok0))
    for a in a_values:
        # block-local coordinates relative to the edge contact: back end (xl = -HALF[0]) sits a behind the edge
        u = xl + HALF[0] - a          # along d from the contact line
        h = zl + HALF[2]              # height above the bottom face
        for p in pitch_values:
            c, s = np.cos(p), np.sin(p)
            for lo in lat_values:
                Pw = edge + np.outer(u * c + h * s, d) + np.outer(yl + lo, lat) + np.outer(-u * s + h * c, up)
                nccs = []
                for cam, g1, f0, ok0 in feats:
                    uv, z = cam.project(Pw)
                    ok = ok0 & (z > 0.05) & (uv[:, 0] > 1) & (uv[:, 0] < cam.W - 2) & (uv[:, 1] > 1) & (uv[:, 1] < cam.H - 2)
                    if ok.sum() < 60:
                        break
                    x, y = f0[ok], _bilinear(g1, uv[ok])
                    x, y = x - x.mean(), y - y.mean()
                    nccs.append(float((x * y).sum() / max(np.sqrt((x * x).sum() * (y * y).sum()), 1e-6)))
                if len(nccs) < len(feats):
                    continue  # both cameras must see the hypothesis: one view alone is ambiguous along its rays
                ncc = float(np.mean(nccs))
                if ncc > best:
                    best, arg = ncc, dict(a_mm=a * 1000, pitch_deg=float(np.degrees(p)), lat_mm=lo * 1000, per_camera=nccs)
    return best, arg


def face_track(images0, images1, pose, direction, shifts):
    """Track the target's top-face texture from images0 (before the push, block at pose) into images1 (after), moving
    the face along `direction` (world, unit) by each shift (m). Returns per shift the best NCC over the two static
    cameras, and per camera the NCC curve. A block still on the tower shows a high NCC at a small shift."""
    P = top_face_points(np.asarray(pose, float))
    d = np.asarray(direction, float)
    best = np.full(len(shifts), -1.0)
    per = {}
    for name in STATIC:
        cam = Camera.static(name)
        g0, g1 = _lum(images0[name]), _lum(images1[name])
        uv0, z0 = cam.project(P)
        ok0 = (z0 > 0.05) & (uv0[:, 0] > 1) & (uv0[:, 0] < cam.W - 2) & (uv0[:, 1] > 1) & (uv0[:, 1] < cam.H - 2)
        f0 = _bilinear(g0, uv0)
        curve = []
        for s in shifts:
            uv, z = cam.project(P + s * d)
            ok = ok0 & (z > 0.05) & (uv[:, 0] > 1) & (uv[:, 0] < cam.W - 2) & (uv[:, 1] > 1) & (uv[:, 1] < cam.H - 2)
            if ok.sum() < 40:
                curve.append(-1.0)
                continue
            a, b = f0[ok], _bilinear(g1, uv[ok])
            a, b = a - a.mean(), b - b.mean()
            curve.append(float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-6)))
        per[name] = curve
        best = np.maximum(best, np.array(curve))
    return best, per
