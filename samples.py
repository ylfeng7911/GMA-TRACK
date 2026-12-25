"""Native-rate GT association samples and independent detector/replay GME inputs."""
import numpy as np
import torch
from model import PROFILES


class Windows:
    """One sequence. Pass clipped, valid MOT rows (frame,id,x,y,w,h,...) to gt."""
    def __init__(self, name, gt, frames, fps, size, stage, device="cpu", raw_gt=None):
        self.name, self.fps, self.device = name, fps, device
        self.cfg = PROFILES[str(fps)]
        self.offsets = np.asarray(self.cfg["offsets_from_end"])
        self.sizes = {name: torch.tensor(size, dtype=torch.float32, device=device)}
        if stage not in ("sta", "lta"):
            raise ValueError(stage)
        self.boxes = self.dense(gt, frames)
        raw = self.boxes if raw_gt is None else self.dense(raw_gt, frames)
        self.labels = {}
        for t in range(2, frames+1):
            self.labels[name, t] = self.motion_label(t, raw, np.asarray(size))
        present = np.isfinite(self.boxes[..., 0])
        rng = np.random.default_rng(46 + int(name.split("-")[-1]))
        gaps, self.index = [], []
        for end in range(1, frames):
            h = end - self.offsets
            ids = present[h[h > 0]].any(0)
            if not gaps:
                gaps = rng.permutation(np.arange(1, round(1.6*fps)+1)).tolist()
            gap = gaps.pop()
            t = end + (1 if stage == "sta" else gap)
            if t <= frames and (ids & present[t]).any() and ids.sum()*present[t].sum() > 1:
                self.index.append((end, t))

    @staticmethod
    def dense(rows, frames):
        t = rows[:, 0].astype(int)
        ids, col = np.unique(rows[:, 1], return_inverse=True)
        if not np.isfinite(rows[:, :6]).all() or (t < 1).any() or (t > frames).any():
            raise ValueError("Invalid MOT rows")
        boxes = np.full((frames+1, len(ids), 4), np.nan, np.float32)
        xyxy = rows[:, 2:6].copy()
        xyxy[:, 2:] += xyxy[:, :2]-1
        boxes[t, col] = xyxy
        if np.isfinite(boxes[..., 0]).sum() != len(rows):
            raise ValueError("Duplicate frame and identity")
        return boxes

    def motion_label(self, t, raw, size):
        def shifts(boxes):
            a = boxes[t] - boxes[t-1]
            return ((a[:, :2]+a[:, 2:])/2)[np.isfinite(a[:, 0])]
        def residual(d):
            return np.median(np.linalg.norm(d-np.median(d, 0), axis=1))
        u, d = shifts(raw), shifts(self.boxes)/size
        kind, target = "uncertain", np.zeros(2)
        if len(u) >= 3 and len(d) >= 3 and residual(u) <= max(2, .5*np.linalg.norm(np.median(u, 0))):
            v = np.median(d, 0)
            if np.linalg.norm(v) <= self.cfg["theta"]:
                kind = "normal"
            elif residual(d) <= self.cfg["dispersion"]:
                kind, target = "large", v
        return kind, torch.tensor(target, dtype=torch.float32, device=self.device)

    def set_replay(self, replay, detections):
        """Sorted replay rows [frame,id,xyxy] and eight-column detector rows."""
        self.replay = {}
        self.detections = {}
        for t, tid, *box in replay:
            self.replay.setdefault(int(t), {})[int(tid)] = box
        for t, _, cls, score, *box in detections:
            if cls == 1 and score >= .3:
                self.detections.setdefault(int(t), []).append(box)

    def motion_input(self, t):
        ids = list(self.replay.get(t-1, {}))
        past = np.full((4, len(ids), 5), np.nan, np.float32)
        for i, offset in enumerate(self.cfg["gme_offsets"]):
            frame = t-offset
            obs = self.replay.get(frame, {})
            for j, tid in enumerate(ids):
                if tid in obs:
                    past[i, j] = [*obs[tid], frame]
        x = torch.tensor(past, device=self.device)
        f = torch.tensor(self.detections.get(t, []), device=self.device, dtype=torch.float32)
        return x[..., :4].contiguous(), x[..., 4:].contiguous(), f.reshape(1, -1, 4)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            name, t = key
            if name != self.name:
                raise KeyError(name)
            return self.motion_input(t)
        end, t = self.index[key]
        def pack(frames):
            x = self.boxes[frames.clip(min=0)]
            ids = np.flatnonzero(np.isfinite(x[..., 0]).any(0))
            x = x[:, ids]
            ts = np.where(np.isfinite(x[..., :1]), frames[:, None, None], np.nan)
            return ids, torch.tensor(x, device=self.device), torch.tensor(ts, dtype=torch.float32, device=self.device)
        pi, p, tp = pack(end-self.offsets)
        fi, f, tf = pack(np.array([t]))
        y = torch.tensor(pi[:, None] == fi, dtype=torch.long, device=self.device)
        return p, tp, f, tf, y, dict(scene=self.name, fps=float(self.fps))
