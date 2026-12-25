"""GME vote features and the explicit-zero candidate scoring head."""
import torch
from torch import nn


@torch.no_grad()
def features(motion, aux, bandwidth, nt, nf, return_centers=False):
    # Four hypotheses, 13 global and 8 local features; slot 0 is always valid.
    shifts = motion.new_zeros(4, 2)
    local_features = motion.new_zeros(4, 8)
    local_features[0, -1] = 1
    valid = torch.zeros(4, dtype=torch.bool, device=motion.device)
    valid[0] = True
    global_features = motion.new_zeros(13)
    global_features[:3] = torch.cat((motion, motion.norm().view(1)))
    global_features[-3:] = motion.new_tensor([nt, nf, nf/max(nt, 1)])
    centers_used = motion.new_zeros(4, 2)
    if aux is not None:
        delta, weights, inside, bins, votes = aux
        centers = bins * bandwidth
        prob = votes / votes.sum().clamp_min(1e-8)
        global_features[8] = -(prob * prob.clamp_min(1e-8).log()).sum()
        eligible = centers.norm(dim=1) > bandwidth
        peaks = [motion.new_zeros(2)]
        heights = []
        for _ in range(3):
            if not eligible.any():
                break
            idx = votes.masked_fill(~eligible, -1).argmax()
            peak = centers[idx]
            peaks.append(peak)
            heights.append(prob[idx])
            eligible = eligible & ((centers-peak).norm(dim=1) > 2*bandwidth)
        for i, center in enumerate(peaks):
            centers_used[i] = center
            sq = ((delta-center)/bandwidth).square().sum(-1)
            w = weights * inside * (-0.5*sq).exp() * (sq <= 9)
            mass = w.sum()
            if i:
                shifts[i] = (w[..., None]*delta).sum((0, 1))/mass.clamp_min(1e-8)
                if shifts[i].norm() <= bandwidth:
                    continue
            valid[i] = True
            local_features[i, :2] = shifts[i]
            local_features[i, 2] = shifts[i].norm()
            local_features[i, 3] = mass/weights.sum().clamp_min(1e-8)
            local_features[i, 4] = w.amax(dim=1).mean()
            local_features[i, 5] = ((delta-shifts[i]).square().sum(-1)*w).sum()/mass.clamp_min(1e-8)
            local_features[i, 6] = (w.amax(dim=1)>0).float().mean()
        for i, h in enumerate(heights[:2]):
            global_features[3+i] = h
        # Compare peak and null with the same kernel mass normalization.
        global_features[5] = local_features[0, 3]
        global_features[6] = global_features[3]-global_features[4]
        global_features[7] = local_features[1, 3]-local_features[0, 3]
        global_features[9] = local_features[1, 4]
    candidate = torch.cat((local_features, global_features.expand(4, -1)), dim=1)
    if return_centers:
        return candidate, shifts, valid, centers_used
    return global_features, candidate, shifts, valid


class DecisionHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('scale', torch.ones(dim))
        self.score = nn.Sequential(nn.Linear(dim,64), nn.LayerNorm(64), nn.SiLU(),
                                   nn.Linear(64,32), nn.SiLU(), nn.Linear(32,1))

    def forward(self, x):
        return self.score((x-self.mean)/self.scale).squeeze(-1)
