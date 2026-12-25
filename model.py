"""GMA-Track networks for native-rate MultiUAV and UAVSwarm."""
from pathlib import Path
import json
import torch
from torch import nn
from torch.nn import functional as F
from twix import TWiX
from gme import GlobalMotionEstimator
from gme_decisions import DecisionHead, features

PROFILES = json.loads(Path(__file__).with_name("profiles.json").read_text())


def association(stage, device="cuda"):
    layers = {"sta": 1, "lta": 4}[stage]
    return TWiX(d_model=32, nhead=16, dim_feedforward=32, num_layers=layers,
                dropout=0.1, inter_pair=True, use_global_motion_token=True,
                inter_num_layers=max(2, layers), device=device).to(device)


class JointSTA(nn.Module):
    def __init__(self, fps, device="cuda"):
        super().__init__()
        self.cfg = PROFILES[str(fps)]
        self.sta = association("sta", device)
        self.gme = GlobalMotionEstimator(self.cfg["bandwidth"], self.cfg["radius"]).to(device)
        self.head = DecisionHead(21).to(device)

    def estimate(self,x,t,size):
        p,tp,f=x
        raw,ok,aux=self.gme(p,tp,f,t,size,return_aux=True)
        feat,sh,mask,centers=features(raw,aux,self.cfg['bandwidth'],int((tp[0,:,0]==t-1).sum()),f.shape[1],return_centers=True)
        # Keep the discrete NMS topology and descriptor values fixed for backward.
        # Re-evaluate only the local weighted means so BidC reaches the vote weights.
        if aux is not None and torch.is_grad_enabled():
            delta,w,inside,_,_=aux
            vectors=[sh[0]]
            for i in range(1,4):
                if mask[i]:
                    sq=((delta-centers[i])/self.cfg['bandwidth']).square().sum(-1)
                    mass=w*inside*(-.5*sq).exp()*(sq<=9)
                    vectors.append((mass[...,None]*delta).sum((0,1))/mass.sum().clamp_min(1e-8))
                else:vectors.append(sh[i])
            sh=torch.stack(vectors)
        logits=self.head(feat).masked_fill(~mask,-torch.inf)
        used=(logits.softmax(0)[:,None]*sh).sum(0)
        return used,raw,ok,sh,mask,logits,feat

    def forward(self,sample,hist,labels,sizes):
        p,tp,f,tf,y,info=sample
        n=info['scene']; size=sizes[n]
        start=int(tp[tp.isfinite()].min());end=int(tf[tf.isfinite()].max())
        increments=[];reg=[];ce=[]
        for t in range(start+1,end+1):
            used,raw,ok,sh,mask,logits,_=self.estimate(hist[n,t],t,size)
            increments.append(used*size)
            kind,target=labels[n,t]
            if kind=='uncertain':continue
            if ok:
                reg.append(F.smooth_l1_loss(raw,target,beta=self.cfg['bandwidth'])*(2 if kind=='large' else 1))
            if kind=='normal':
                ce.append(-logits.log_softmax(0)[0])
            else:
                dist=(sh[1:].detach()-target).norm(dim=1).masked_fill(~mask[1:],torch.inf)
                best,k=dist.min(0)
                if best<2*self.cfg['bandwidth']:ce.append(-logits.log_softmax(0)[k+1])
        curve=torch.stack([size.new_zeros(2)]+increments).cumsum(0)
        def relative(box,frames):
            idx=(frames.squeeze(-1)-start).nan_to_num().long()
            return box-curve[idx].repeat(1,1,2)
        scores=self.sta(relative(p,tp),tp,relative(f,tf),tf,fps=info['fps'])
        zero=scores.new_zeros(())
        return scores,y,torch.stack(reg).mean() if reg else zero,torch.stack(ce).mean() if ce else zero
