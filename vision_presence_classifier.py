"""
Vision Presence Classifier (Patch 7.42a).
Predicts P(Enemy Ward Exists in Objective k | Live Telemetry).

Solves the "Wasted Sentry" problem:
Before placing a sentry in an objective, estimates the probability that
an active enemy observer ward is actually present.
"""

from typing import Dict, List, Tuple, Optional
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from territory_vision import DotaTerritoryModel
from game_state_classifier import UnsupervisedGameStateClassifier
from objective_ward_predictor import TACTICAL_OBJECTIVES
from opendota_api import OpenDotaAPI


class VisionPresenceNet(nn.Module):
    """
    MLP Binary Classifier predicting ward existence probability.
    """
    def __init__(self, in_dim: int = 13):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x)).squeeze(-1)


class VisionPresenceClassifier:
    """
    Trains and infers P(Vision Exists in Objective | Telemetry).
    """
    def __init__(self, device: Optional[str] = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model: Optional[VisionPresenceNet] = None
        self.territory_model = DotaTerritoryModel(grid_size=64)
        self.api = OpenDotaAPI()

    def _extract_feature_vector(self, match_data: Dict, all_wards: List[Dict],
                                time_seconds: int, allied_team: str,
                                objective_name: str) -> np.ndarray:
        """
        Extract the 13-dimensional GSI and objective telemetry vector.
        """
        ox, oy, r = TACTICAL_OBJECTIVES[objective_name]
        masks = self.territory_model.compute_territory_masks(match_data, all_wards, time_seconds, allied_team)
        enemy_neg = masks['enemy_negative_territory']
        allied_vis = masks['allied_vision']
        terr_pct = float(np.mean(allied_vis > 0.3))
        act_allied = len(self.territory_model.get_active_wards(all_wards, time_seconds, allied_team))

        gsi_feat = UnsupervisedGameStateClassifier.extract_features(
            match_data, time_seconds, allied_team, terr_pct, act_allied
        )

        rad_b = self.territory_model.get_alive_towers(match_data, time_seconds, 'radiant')
        dire_b = self.territory_model.get_alive_towers(match_data, time_seconds, 'dire')
        allied_towers = list(rad_b.values()) if allied_team == 'radiant' else list(dire_b.values())
        enemy_towers = list(dire_b.values()) if allied_team == 'radiant' else list(rad_b.values())

        minute = time_seconds // 60
        is_day = 1.0 if (minute // 5) % 2 == 0 else 0.0
        restock_prog = (time_seconds % 135) / 135.0

        gx, gy = self.territory_model.cell_to_grid(ox, oy)
        obj_enemy_neg = float(enemy_neg[gy, gx])
        obj_allied_vis = float(allied_vis[gy, gx])

        d_allied_t = min([np.hypot(ox - c[0], oy - c[1]) for c in allied_towers]) / 100.0 if allied_towers else 1.0
        d_enemy_t = min([np.hypot(ox - c[0], oy - c[1]) for c in enemy_towers]) / 100.0 if enemy_towers else 1.0

        feat_vec = np.concatenate([
            gsi_feat,
            [is_day, restock_prog, obj_enemy_neg, obj_allied_vis, d_allied_t, d_enemy_t]
        ])
        return feat_vec

    def train(self, train_matches: List[Dict], epochs: int = 25, lr: float = 3e-3):
        """
        Train the presence classifier on historical match telemetry.
        """
        X, Y = [], []
        obj_names = list(TACTICAL_OBJECTIVES.keys())

        for d in train_matches:
            wds = self.api.extract_ward_data(d)
            dur = d.get('duration', 2400)
            for t in range(120, dur - 60, 60):
                for allied in ['radiant', 'dire']:
                    enemy = 'dire' if allied == 'radiant' else 'radiant'
                    active_enemy = [w for w in wds if w.get('team') == enemy and w.get('type') == 'observer'
                                    and w['time'] <= t < (w.get('left_time') or (w['time'] + w.get('lifespan', 360)))]

                    for name in obj_names:
                        ox, oy, r = TACTICAL_OBJECTIVES[name]
                        has_ward = 1.0 if any(np.hypot(w['x'] - ox, w['y'] - oy) <= r for w in active_enemy) else 0.0
                        feat_vec = self._extract_feature_vector(d, wds, t, allied, name)
                        X.append(feat_vec)
                        Y.append(has_ward)

        X_t = torch.tensor(np.array(X, dtype=np.float32), device=self.device)
        Y_t = torch.tensor(np.array(Y, dtype=np.float32), device=self.device)

        # Weighted loss to handle 81% empty vs 19% present imbalance
        pos_ratio = max(0.01, float(np.mean(Y)))
        pos_weight = torch.tensor([(1.0 - pos_ratio) / pos_ratio], device=self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        self.model = VisionPresenceNet(in_dim=13).to(self.device)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)

        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(X_t, Y_t),
            batch_size=64,
            shuffle=True
        )

        for epoch in range(epochs):
            self.model.train()
            for bx, by in loader:
                optimizer.zero_grad()
                # Access inner sequential layer for logits
                logits = self.model.net(bx).squeeze(-1)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()

    def predict_presence_probability(self, match_data: Dict, all_wards: List[Dict],
                                     time_seconds: int, allied_team: str,
                                     objective_name: str) -> float:
        """
        Estimate P(Enemy Ward Exists in Objective | Telemetry).
        """
        if self.model is None or objective_name not in TACTICAL_OBJECTIVES:
            return 0.5

        feat = self._extract_feature_vector(match_data, all_wards, time_seconds, allied_team, objective_name)
        self.model.eval()
        with torch.no_grad():
            t_feat = torch.tensor(feat, dtype=torch.float32, device=self.device).unsqueeze(0)
            prob = self.model(t_feat).item()
        return float(prob)

    def should_deward(self, match_data: Dict, all_wards: List[Dict],
                      time_seconds: int, allied_team: str,
                      objective_name: str, threshold: float = 0.50) -> Tuple[bool, float]:
        """
        Decision rule: Returns (True, probability) if vision is suspected.
        """
        prob = self.predict_presence_probability(match_data, all_wards, time_seconds, allied_team, objective_name)
        return (prob >= threshold), prob
