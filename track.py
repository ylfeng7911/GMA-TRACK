"""Online inference with native-rate GMA-Track and KF-Medium."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from cascade import Cascade_TWiX
from structures.locator import Box
from structures.observation import Observation
from model import JointSTA, association
from motion import CenterKF
from gme import relative_boxes


class FrameCompensation:
    def __init__(self,n,device):
        self.G=torch.zeros(n+1,2,device=device)
    def update(self,t,increment):
        self.G[t]=self.G[t-1]+increment
    def inputs(self,p,tp,f,tf):
        return relative_boxes(p,tp,self.G),tp,relative_boxes(f,tf,self.G),tf


def apply_sta(net,cache):
    # Register on STA only. Arguments are temporary tensors; observation objects
    # and the separate LTA model never see relative coordinates.
    def hook(module,args):
        return (*cache.inputs(*args[:4]),*args[4:])
    return net.register_forward_pre_hook(hook)



class Tracker(Cascade_TWiX):
    def load_tensors(self, dict_tracks, detections, WP):
        args = super().load_tensors(dict_tracks, detections, WP)
        if WP != 4:
            return args
        # GME uses actual timestamps, unlike the recent-observation STA window.
        frames = self.t - np.array(self.gme_offsets)
        a = np.full((4, len(dict_tracks), 5), np.nan, np.float32)
        for i, track in enumerate(dict_tracks.values()):
            idx = np.searchsorted(track.frames, frames).clip(max=len(track.frames)-1)
            ok = track.frames[idx] == frames
            a[ok, i, :4] = track.coordinates[idx[ok]]
            a[ok, i, 4] = frames[ok]
        x = torch.from_numpy(a).cuda()
        return x[:, :, :4].contiguous(), x[:, :, 4:].contiguous(), *args[2:]


@torch.inference_mode()
def run(scene, detections, joint, lta):
    tr = Tracker(scene, detections)
    tr.gme_offsets = joint.cfg["gme_offsets"]
    cache = FrameCompensation(len(scene.list_frames), "cuda")
    hook = apply_sta(joint.sta, cache)
    kf = CenterKF(.2)
    kf.frame=1
    kf.observe(tr.alive_tracks,1,0.)
    fusion=joint.sta.register_forward_hook(kf.hook)
    size=torch.tensor([scene.width,scene.height],device='cuda')
    try:
        for t in scene.list_frames[1:]:
            tr.t=t
            kf.predict(tr.alive_tracks,t)
            ds=list(tr.all_detections[t])
            p,tp,f,_=tr.load_tensors(tr.alive_tracks,ds,4)
            used=joint.estimate((p,tp,f),t,size)[0]
            cache.update(t,used*size)
            # Switch to the original valid-observation packer for association only.
            tr.matching(tr.alive_tracks,ds,t,tr.theta_1,joint.sta,round(.8*scene.fps))
            tr.matching(tr.unmatched_tracks,tr.unmatched_dets,t,tr.theta_2,lta,round(1.6*scene.fps))
            tr.kill_and_update_tracks()
            tr.create_new_tracks(t)
            tr.update_states()
            kf.observe(tr.alive_tracks,t,cache.G[t].cpu().numpy())
        assert cache.G.isfinite().all()
        tr.memory.update(tr.alive_tracks)
        return tr.memory
    finally:
        fusion.remove()
        hook.remove()

def main():
    parser = argparse.ArgumentParser()
    for key in ("sta", "lta", "detections", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("width", "height", "frames"):
        parser.add_argument("--" + key, type=int, required=True)
    parser.add_argument("--fps", type=int, choices=[25, 30], required=True)
    args = parser.parse_args()
    scene = SimpleNamespace(first_frame=1, list_frames=range(1, args.frames+1),
                            width=args.width, height=args.height, fps=args.fps,
                            dict_COI={1: "pedestrian"})
    detections = {t: [] for t in scene.list_frames}
    if args.detections.stat().st_size:
        rows = pd.read_csv(args.detections, sep=r"\s+", header=None)
        if rows.shape[1] != 8 or not np.isfinite(rows.values).all():
            raise ValueError("Expected eight finite detection columns")
        for t, _, cls, score, x, y, u, v in rows.itertuples(index=False, name=None):
            if t not in detections or u < x or v < y:
                raise ValueError("Invalid frame or box")
            if cls == 1 and score >= .3:
                detections[t].append(Observation("pedestrian", score, int(t),
                                                  Box([x,y,u,v]), 0, "_DET_"))
    joint = JointSTA(args.fps)
    lta = association("lta")
    for model, path in [(joint, args.sta), (lta, args.lta)]:
        ck = torch.load(path, map_location="cpu")
        if ck.get("config", {}).get("fps", args.fps) != args.fps:
            raise ValueError("Checkpoint FPS mismatch")
        model.load_state_dict(ck["state_dict"], strict=True)
        model.eval()
    tracks = run(scene, detections, joint, lta)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        for tid, track in tracks.items():
            for obs in track:
                b = obs.locator
                stream.write(f"{obs.frame},{tid},{b.xmin},{b.ymin},{b.width},{b.height},{obs.score:.3f},1,1,1\n")


if __name__ == "__main__":
    main()
