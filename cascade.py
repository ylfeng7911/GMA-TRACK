"""C-TWiX assignment and track lifecycle, adapted from Guepardow/TWiX."""
from typing import Dict, List
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from structures.track import Track
from structures.observation import Observation

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Cascade_TWiX:
    def __init__(self, scene, detections):
        self.scene = scene
        self.all_detections = detections
        self.theta_1, self.theta_2 = -0.4, -0.2
        self.max_age = 1.6
        self.min_score_new = 0.7
        self.alive_tracks = {}
        self.unmatched_tracks = {}
        self.unmatched_dets = []
        self.memory = {}
        self.n_objectIDs = 0
        self.initialize_first_frame()

    def initialize_first_frame(self):

        # Gives an objectID to all detections at the first frame
        for obs in self.all_detections[self.scene.first_frame]:
            new_objectID = self.n_objectIDs+1
            self.alive_tracks[new_objectID] = Track(objectID=new_objectID, classe=obs.classe, locator=obs.locator, frame=self.scene.first_frame, score=obs.score)
            self.n_objectIDs += 1  # increments the number of total tracked objects

    def load_tensors(self, dict_tracks: Dict[int, Track], detections: List[Observation], WP: int):

        list_objectID_past = dict_tracks.keys()
        NP = len(list_objectID_past)
        NF = len(detections)

        if len(dict_tracks) == 0:

            coordsP = torch.zeros((WP, 0, 4)).to(DEVICE)
            framesP = torch.zeros((WP, 0, 1)).to(DEVICE)

        else:

            # Tensors from the past tracklets. NaN is used for padding when a tracklet is too short.
            coordsP = float('nan') * np.ones((WP, NP, 4), dtype=np.float32)    # WP x NP x 4
            framesP = float('nan') * np.ones((WP, NP, 1), dtype=np.float32)    # WP x NP x 1

            for idx_obj, objectID in enumerate(list_objectID_past):
                idx_w = 0
                for df in range(min(WP, len(dict_tracks[objectID].coordinates))):
                    coordsP[idx_w, idx_obj, :] = dict_tracks[objectID].coordinates[-df-1]
                    framesP[idx_w, idx_obj, 0] = dict_tracks[objectID].frames[-df-1]
                    idx_w += 1

            coordsP = torch.from_numpy(coordsP).to(DEVICE)   # WP x NP x 4
            framesP = torch.from_numpy(framesP).to(DEVICE)   # WP x NP x 1

        if len(detections) == 0:

            coordsF = torch.zeros((1, 0, 4)).to(DEVICE)
            framesF = torch.zeros((1, 0, 1)).to(DEVICE)

        else:

            # Tensors from the future tracklets. NaN is used for padding when a tracklet is too short.
            coordsF = np.array([obs.locator.coordinates for obs in detections])         # NF x 4
            framesF = np.array([obs.frame for obs in detections])                       # NF

            coordsF = torch.from_numpy(coordsF).unsqueeze(0).to(DEVICE)                   # 1 x NF x 4
            framesF = torch.from_numpy(framesF).unsqueeze(0).unsqueeze(2).to(DEVICE)      # 1 x NF x 1

        assert coordsP.shape == (WP, NP, 4)
        assert framesP.shape == (WP, NP, 1)

        assert coordsF.shape == (1, NF, 4)
        assert framesF.shape == (1, NF, 1)

        return tuple(x.float() for x in (coordsP, framesP, coordsF, framesF))

    def matching(self, dict_of_tracks: Dict[int, Track], obsColl: List[Observation], frame: int, theta: float, model, WP: int):

        self.unmatched_tracks = {}
        self.unmatched_dets = []

        for classe in self.scene.dict_COI.values():

            dict_of_tracks_classe = {objectID: track for objectID, track in dict_of_tracks.items() if track.classe == classe}
            objectIDs = list(dict_of_tracks_classe.keys())

            obsColl_classe = [obs for obs in obsColl if obs.classe == classe]

            if not (objectIDs and obsColl_classe):
                cost_matrix = np.empty((0, 0))

            else:
                with torch.no_grad():
                    with torch.autocast(device_type=DEVICE):
                        coordsP, framesP, coordsF, framesF = self.load_tensors(dict_of_tracks_classe, obsColl_classe, WP=WP)
                        affinities = model(coordsP, framesP, coordsF, framesF, fps=torch.tensor(self.scene.fps))
                        affinities = affinities.detach().cpu().numpy() # between -1 and 1
                        cost_matrix = 1 - affinities

            # Match tracks with detections using the Hungarian algorithm
            row_ind_all, col_ind_all = linear_sum_assignment(cost_matrix)

            # Filter assignments that are above a certain level of affinity
            row_ind = [i for i, j in zip(row_ind_all, col_ind_all) if 1-cost_matrix[i, j] > theta]
            col_ind = [j for i, j in zip(row_ind_all, col_ind_all) if 1-cost_matrix[i, j] > theta]
            assert len(row_ind) == len(col_ind)

            # Update matched tracks by concatenating the coordinates
            for i, j in zip(row_ind, col_ind):
                objectID = objectIDs[i]
                self.alive_tracks[objectID].add_observation(locator=obsColl_classe[j].locator, frame=frame, score=obsColl_classe[j].score)

            for i in range(len(dict_of_tracks_classe)):
                if i not in row_ind:
                    self.unmatched_tracks[objectIDs[i]] = dict_of_tracks_classe[objectIDs[i]]

            for j in range(len(obsColl_classe)):
                if j not in col_ind:
                    self.unmatched_dets = self.unmatched_dets + [obsColl_classe[j]]

    def create_new_tracks(self, frame: int):

        for obs in self.unmatched_dets:

            if obs.score > self.min_score_new:
                new_objectID = self.n_objectIDs+1
                self.alive_tracks[new_objectID] = Track(objectID=new_objectID, classe=obs.classe, locator=obs.locator, frame=frame, score=obs.score)
                self.n_objectIDs += 1  # increments the number of total tracked objects

    def kill_and_update_tracks(self):

        objectID_to_kill = []  # need a list to avoid error 'dictionary changed size during iteration'
        for objectID, track in self.unmatched_tracks.items():
            if track.age > self.max_age:
                objectID_to_kill.append(objectID)
            else:
                self.alive_tracks[objectID] = self.unmatched_tracks[objectID]
                self.alive_tracks[objectID].age += 1/self.scene.fps  # age in seconds

        for objectID in objectID_to_kill:
            self.memory[objectID] = self.unmatched_tracks[objectID]
            self.unmatched_tracks.pop(objectID)
            self.alive_tracks.pop(objectID)

    def update_states(self):

        for objectID, track in self.alive_tracks.items():
            self.alive_tracks[objectID].state = track.coordinates[-1]
