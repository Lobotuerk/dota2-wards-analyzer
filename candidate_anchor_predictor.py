"""
Iteration 1: Candidate Anchor Spatial Prediction Model.
Paper / Reference: "Spatial Discretization & POI Modeling in MOBAs" (Chitayat et al., 2020)
Replaces continuous 2D raster pixel regression with discriminative ranking
over strategic canonical ward anchors (cliffs, choke points, high grounds).
"""

from typing import Dict, List, Tuple, Optional
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, fcluster

from territory_vision import DotaTerritoryModel
from game_state_classifier import UnsupervisedGameStateClassifier
from team_profiler import TeamStyleProfiler
from neural_state_encoder import NeuralGameStateEncoder
from opendota_api import OpenDotaAPI


SENTRY_RADIUS_WORLD = 1000.0
SENTRY_RADIUS_CELLS = SENTRY_RADIUS_WORLD / 128.0


class AnchorScoringNet(nn.Module):
    """
    Neural network that ranks strategic candidate anchors conditioned on
    unsupervised game state, team style profile, and live territory masks.
    """
    def __init__(self, in_ctx: int = 31, num_anchors: int = 50):
        super().__init__()
        self.ctx_net = nn.Sequential(
            nn.Linear(in_ctx, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, num_anchors)
        )
        self.terr_gate = nn.Parameter(torch.tensor(2.5))
        self.bias = nn.Parameter(torch.zeros(num_anchors))

    def forward(self, ctx: torch.Tensor, terr: torch.Tensor) -> torch.Tensor:
        logits = self.ctx_net(ctx) + self.bias
        # Penalize anchors that are currently in allied sight lines (not in enemy territory)
        scores = logits + self.terr_gate * torch.log(terr + 1e-4)
        return scores


class CandidateAnchorPredictor:
    """
    Candidate Anchor-based ward predictor.
    """
    def __init__(self, num_anchors: int = 50, cluster_threshold_cells: float = 7.0,
                 device: Optional[str] = None):
        self.num_anchors = num_anchors
        self.cluster_threshold = cluster_threshold_cells
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.territory_model = DotaTerritoryModel(grid_size=64)
        self.state_encoder = NeuralGameStateEncoder(n_clusters=6, latent_dim=16)
        self.team_profiler = TeamStyleProfiler(n_archetypes=4)
        self.api = OpenDotaAPI()

        self.anchors: Optional[np.ndarray] = None
        self.model: Optional[AnchorScoringNet] = None

    def discover_anchors(self, train_matches: List[Dict]):
        """
        Discover the most prominent strategic warding anchors on Patch 7.42a from training matches.
        """
        all_coords = []
        for d in train_matches:
            wds = self.api.extract_ward_data(d)
            for w in wds:
                if w.get('type') == 'observer' and w.get('x') is not None and w.get('y') is not None:
                    all_coords.append([float(w['x']), float(w['y'])])

        coords_arr = np.array(all_coords, dtype=np.float32)
        dists = pdist(coords_arr)
        z = linkage(dists, method='complete')
        labels = fcluster(z, t=self.cluster_threshold, criterion='distance')

        counts = []
        for cid in np.unique(labels):
            pts = coords_arr[labels == cid]
            counts.append((len(pts), np.mean(pts, axis=0)))

        counts.sort(key=lambda x: x[0], reverse=True)
        # Keep top anchors
        self.anchors = np.array([x[1] for x in counts[:self.num_anchors]], dtype=np.float32)
        print(f"Discovered and indexed top {len(self.anchors)} strategic anchors.")

    def train(self, train_matches: List[Dict], epochs: int = 40, lr: float = 3e-3) -> float:
        """
        Train the anchor ranking neural network.
        """
        self.discover_anchors(train_matches)
        self.team_profiler.fit_team_profiles(train_matches, self.api)

        # Build training moments
        samples = []
        state_feats = []

        for d in train_matches:
            wds = self.api.extract_ward_data(d)
            dur = d.get('duration', 2400)
            rad_id = str(d.get('radiant_team_id') or 'Radiant')
            dire_id = str(d.get('dire_team_id') or 'Dire')

            for t in range(120, dur - 60, 60):
                for allied in ['radiant', 'dire']:
                    enemy = 'dire' if allied == 'radiant' else 'radiant'
                    enemy_team = rad_id if enemy == 'radiant' else dire_id

                    active = [w for w in wds if w.get('team') == enemy and w.get('type') == 'observer'
                              and w['time'] <= t < (w.get('left_time') or (w['time'] + w.get('lifespan', 360)))]
                    if not active:
                        continue

                    masks = self.territory_model.compute_territory_masks(d, wds, t, allied)
                    enemy_neg = masks['enemy_negative_territory']
                    allied_vis = masks['allied_vision']
                    terr_pct = float(np.mean(allied_vis > 0.3))
                    act_allied = len(self.territory_model.get_active_wards(wds, t, allied))

                    feat = UnsupervisedGameStateClassifier.extract_features(d, t, allied, terr_pct, act_allied)
                    state_feats.append(feat)

                    # Binary hit mask for anchors
                    hits = np.zeros(len(self.anchors), dtype=np.float32)
                    for j, a in enumerate(self.anchors):
                        if any(np.hypot(w['x'] - a[0], w['y'] - a[1]) <= SENTRY_RADIUS_CELLS for w in active):
                            hits[j] = 1.0

                    # Territory value at each anchor
                    a_terr = np.array([
                        enemy_neg[self.territory_model.cell_to_grid(a[0], a[1])[1],
                                  self.territory_model.cell_to_grid(a[0], a[1])[0]]
                        for a in self.anchors
                    ], dtype=np.float32)

                    samples.append({
                        'feat': feat,
                        'enemy_team': enemy_team,
                        'cand_terr': a_terr,
                        'hits': hits
                    })

        self.state_encoder.train_encoder(np.array(state_feats))

        X_context, X_terr, Y_hits = [], [], []
        for s in samples:
            _, _, z_lat = self.state_encoder.encode(s['feat'])
            prof = self.team_profiler.get_team_profile(s['enemy_team'])
            ctx = np.concatenate([s['feat'], z_lat, prof])
            X_context.append(ctx)
            X_terr.append(s['cand_terr'])
            Y_hits.append(s['hits'])

        X_ctx_t = torch.tensor(np.array(X_context), dtype=torch.float32, device=self.device)
        X_terr_t = torch.tensor(np.array(X_terr), dtype=torch.float32, device=self.device)
        Y_t = torch.tensor(np.array(Y_hits), dtype=torch.float32, device=self.device)

        self.model = AnchorScoringNet(in_ctx=31, num_anchors=len(self.anchors)).to(self.device)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)

        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(X_ctx_t, X_terr_t, Y_t),
            batch_size=32,
            shuffle=True
        )

        final_loss = 0.0
        for epoch in range(epochs):
            self.model.train()
            tot_loss = 0.0
            for bc, bt, by in loader:
                optimizer.zero_grad()
                scores = self.model(bc, bt)
                probs = F.softmax(scores, dim=-1)
                pos_probs = torch.sum(probs * by, dim=-1).clamp(min=1e-7)
                loss = -torch.mean(torch.log(pos_probs))
                loss.backward()
                optimizer.step()
                tot_loss += loss.item()
            final_loss = tot_loss / len(loader)

        return float(final_loss)

    def predict_top_anchors(self, match_data: Dict, all_wards: List[Dict],
                            time_seconds: int, allied_team: str,
                            top_k: int = 5, diverse_nms: bool = True,
                            tower_proximity_weight: float = 1.2) -> List[Dict]:
        """
        Predict top recommended anchor spots to place sentries at time_seconds.
        Applies Front-Line Tower Proximity modulation and Diverse NMS.
        """
        if self.model is None or self.anchors is None:
            return []

        enemy_side = 'dire' if allied_team == 'radiant' else 'radiant'
        rad_id = str(match_data.get('radiant_team_id') or 'Radiant')
        dire_id = str(match_data.get('dire_team_id') or 'Dire')
        enemy_team = rad_id if enemy_side == 'radiant' else dire_id

        masks = self.territory_model.compute_territory_masks(match_data, all_wards, time_seconds, allied_team)
        enemy_neg = masks['enemy_negative_territory']
        allied_vis = masks['allied_vision']
        terr_pct = float(np.mean(allied_vis > 0.3))
        act_allied = len(self.territory_model.get_active_wards(all_wards, time_seconds, allied_team))

        feat = UnsupervisedGameStateClassifier.extract_features(match_data, time_seconds, allied_team, terr_pct, act_allied)
        _, _, z_lat = self.state_encoder.encode(feat)
        prof = self.team_profiler.get_team_profile(enemy_team)
        ctx = np.concatenate([feat, z_lat, prof])

        cand_terr = np.array([
            enemy_neg[self.territory_model.cell_to_grid(a[0], a[1])[1],
                      self.territory_model.cell_to_grid(a[0], a[1])[0]]
            for a in self.anchors
        ], dtype=np.float32)

        # Compute distance to living towers (Front-Line proximity prior)
        rad_b = self.territory_model.get_alive_towers(match_data, time_seconds, 'radiant')
        dire_b = self.territory_model.get_alive_towers(match_data, time_seconds, 'dire')
        living_towers = list(rad_b.values()) + list(dire_b.values())

        tower_prox = np.ones(len(self.anchors), dtype=np.float32)
        if living_towers:
            for i, a in enumerate(self.anchors):
                min_d = min(np.hypot(a[0] - c[0], a[1] - c[1]) for c in living_towers) * 128.0
                tower_prox[i] = np.exp(-max(0.0, min_d - 2000.0)**2 / (2.0 * 2800.0**2))

        self.model.eval()
        with torch.no_grad():
            c_t = torch.tensor(ctx, dtype=torch.float32, device=self.device).unsqueeze(0)
            t_t = torch.tensor(cand_terr, dtype=torch.float32, device=self.device).unsqueeze(0)
            scores = self.model(c_t, t_t).squeeze(0).cpu().numpy()

        # Modulate scores with tower proximity
        if tower_proximity_weight > 0.0:
            scores = scores + tower_proximity_weight * np.log(np.clip(tower_prox, 1e-4, 1.0))

        probs = np.exp(scores - np.max(scores))
        probs /= np.sum(probs)

        order = np.argsort(probs)[::-1]
        results = []
        for idx in order:
            cand_pos = self.anchors[idx]
            if diverse_nms and any(np.hypot(cand_pos[0] - prev['cell_x'], cand_pos[1] - prev['cell_y']) <= SENTRY_RADIUS_CELLS * 1.8 for prev in results):
                continue
            results.append({
                'rank': len(results) + 1,
                'cell_x': float(cand_pos[0]),
                'cell_y': float(cand_pos[1]),
                'confidence': float(probs[idx])
            })
            if len(results) >= top_k:
                break
        return results

    def evaluate_on_matches(self, test_matches: List[Dict],
                            sample_interval_seconds: int = 120) -> Dict:
        """
        Evaluate Sentry Hit Rates across held-out test matches.
        """
        hits_1, hits_3, hits_5 = [], [], []

        for d in test_matches:
            wds = self.api.extract_ward_data(d)
            dur = d.get('duration', 2400)
            for t in range(120, dur - 60, sample_interval_seconds):
                for allied in ['radiant', 'dire']:
                    enemy = 'dire' if allied == 'radiant' else 'radiant'
                    active = [w for w in wds if w.get('team') == enemy and w.get('type') == 'observer'
                              and w['time'] <= t < (w.get('left_time') or (w['time'] + w.get('lifespan', 360)))]
                    if not active:
                        continue

                    top_spots = self.predict_top_anchors(d, wds, t, allied, top_k=5)
                    if not top_spots:
                        continue

                    h1 = any(np.hypot(w['x'] - top_spots[0]['cell_x'], w['y'] - top_spots[0]['cell_y']) <= SENTRY_RADIUS_CELLS for w in active)
                    h3 = any(min(np.hypot(w['x'] - s['cell_x'], w['y'] - s['cell_y']) for s in top_spots[:3]) <= SENTRY_RADIUS_CELLS for w in active)
                    h5 = any(min(np.hypot(w['x'] - s['cell_x'], w['y'] - s['cell_y']) for s in top_spots[:5]) <= SENTRY_RADIUS_CELLS for w in active)

                    hits_1.append(h1)
                    hits_3.append(h3)
                    hits_5.append(h5)

        return {
            'num_moments': len(hits_1),
            'top1_hit_rate': float(np.mean(hits_1) * 100) if hits_1 else 0.0,
            'top3_hit_rate': float(np.mean(hits_3) * 100) if hits_3 else 0.0,
            'top5_hit_rate': float(np.mean(hits_5) * 100) if hits_5 else 0.0
        }
