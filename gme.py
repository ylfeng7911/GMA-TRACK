"""Significant apparent translation in units of image width and height."""
import torch
from torch import nn


def relative_boxes(boxes, frames, cumulative):
    index = frames.squeeze(-1).nan_to_num().long()
    return boxes - cumulative[index].repeat(1, 1, 2)


def center_size(box):
    return torch.cat(((box[..., :2]+box[..., 2:])/2, box[..., 2:]-box[..., :2]), -1)


class GlobalMotionEstimator(nn.Module):
    def __init__(self, bandwidth, radius, min_tracks=3):
        super().__init__()
        self.bandwidth = bandwidth
        self.radius = radius
        self.min_tracks = min_tracks
        self.past = nn.Sequential(nn.Linear(13,64), nn.ReLU(), nn.Linear(64,64))
        self.future = nn.Sequential(nn.Linear(4,64), nn.ReLU(), nn.Linear(64,64))
        self.vote = nn.Sequential(nn.Linear(130,64), nn.ReLU(), nn.Linear(64,1))

    def forward(self, boxes, frames, detections, t, size, learned=True, return_aux=False):
        # Online load_tensors packs observations newest first. Stale tracks
        # would turn a multi-frame displacement into a false single step.
        keep = frames[0,:,0] == t-1
        zero = boxes.new_zeros(2)
        if keep.sum() < self.min_tracks or detections.shape[1] == 0:
            return (zero, False, None) if return_aux else (zero, False)
        p = center_size(boxes[:,keep]) / size.repeat(2)
        f = center_size(detections[0]) / size.repeat(2)
        dt = frames[:-1,keep] - frames[1:,keep]
        valid = dt.isfinite() & (dt>0)
        vel = ((p[:-1,:,:2]-p[1:,:,:2])/dt).nan_to_num()
        delta = f[None,:,:2]-p[0,:,None,:2]
        inside = delta.abs().amax(-1) <= self.radius
        if not inside.any():
            return (zero, False, None) if return_aux else (zero, False)
        if learned:
            history = torch.cat([p[0],vel.transpose(0,1).flatten(1),
                                 valid[:,:,0].T.float()],1)
            hp,hf = self.past(history),self.future(f)
            pair = torch.cat([hp[:,None].expand(-1,len(f),-1),
                              hf[None].expand(len(hp),-1,-1),delta],-1)
            weights = self.vote(pair).squeeze(-1).sigmoid()
        else:
            weights = torch.ones_like(delta[:,:,0])
        weights = weights * inside
        weights = weights / weights.sum(1,keepdim=True).clamp_min(1.)
        # Sparse histogram over supported displacements; no clamping outliers
        # into border bins. The local continuous estimator keeps gradients.
        bins, idx = torch.unique(torch.round(delta[inside]/self.bandwidth).long(),
                                 dim=0,return_inverse=True)
        votes = weights.new_zeros(len(bins)).scatter_add_(0,idx,weights[inside].detach())
        peak = bins[votes.argmax()].float()*self.bandwidth
        sq = ((delta-peak)/self.bandwidth).square().sum(-1)
        local = weights * torch.exp(-.5*sq) * (sq<=9.)
        motion = (local[:,:,None]*delta).sum((0,1))/local.sum().clamp_min(1e-8)
        if return_aux:
            return motion, True, (delta, weights, inside, bins, votes)
        return motion, True
