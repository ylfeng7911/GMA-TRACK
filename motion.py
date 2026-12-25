"""Recursive, independent-axis constant velocity filter in GME-relative pixels."""
import numpy as np
import torch


class CenterKF:
    def __init__(self, acceleration, measurement=.5, initial_velocity=1.):
        self.r = measurement**2
        self.p0 = np.diag([self.r, initial_velocity**2])
        self.F = np.array([[1., 1.], [0., 1.]])
        self.Q = acceleration**2 * np.array([[.25, .5], [.5, 1.]])
        self.bank = {}
        self.frame = 0

    def observe(self, tracks, t, offset):
        # Each row is one track. Both axes share a 2x2 covariance.
        assert t == self.frame
        ids = list(tracks)
        if not ids:
            self.bank = {}
            return
        obs = np.asarray([v.coordinates[-1] for v in tracks.values()], dtype=float)
        z = (obs[:, :2] + obs[:, 2:]) / 2 - offset
        x = np.stack((z, np.zeros_like(z)), axis=1)
        P = np.broadcast_to(self.p0, (len(ids), 2, 2)).copy()
        old = [j for j,k in enumerate(ids) if k in self.bank]
        if old:
            x[old] = [self.bank[ids[j]][0] for j in old]
            P[old] = [self.bank[ids[j]][1] for j in old]
            update = [j for j in old if tracks[ids[j]].frames[-1] == t]
            if update:
                prior = P[update]
                gain = prior[:, :, 0] / (prior[:, :1, 0] + self.r)
                x[update] += gain[:, :, None] * (z[update] - x[update, 0])[:, None, :]
                # Joseph form keeps the covariance positive semidefinite.
                A = np.eye(2) - gain[:, :, None] * np.array([1., 0.])
                P[update] = A @ prior @ A.transpose(0,2,1) + self.r * gain[:,:,None] * gain[:,None,:]
        self.bank = dict(zip(ids, zip(x, P)))

    def predict(self, tracks, t):
        assert t == self.frame + 1 and tracks.keys() == self.bank.keys()
        self.frame = t
        if tracks:
            x, P = map(np.asarray, zip(*(self.bank[k] for k in tracks)))
            x = self.F @ x
            P = self.F @ P @ self.F.T + self.Q
            self.bank = dict(zip(tracks, zip(x, P)))
            self.centers = x[:, 0].copy()

    def hook(self, module, args, output):
        p, _, f, _ = args
        center = torch.as_tensor(self.centers, dtype=torch.float32, device=p.device)
        assert len(center)==p.shape[1]
        half = (p[0,:,2:] - p[0,:,:2]) * .5
        pred = torch.cat((center-half, center+half), dim=-1)
        a, b = pred[:,None], f[0,None].float()
        lo = torch.maximum(a[...,:2], b[...,:2])
        hi = torch.minimum(a[...,2:], b[...,2:])
        inter = (hi-lo+1).clamp_min(0).prod(-1)
        def area(v):
            return (v[...,2:]-v[...,:2]+1).clamp_min(0).prod(-1)
        iou = inter / (area(a)+area(b)-inter).clamp_min(1e-6)
        assert iou.shape==output.shape
        return .5*output.float()+.5*(2*iou.clamp(0,1)-1)
