"""
Unsupervised game state classifier for Dota 2.
Clusters in-game telemetry into tactical states (Laning, Farming, Ahead/Aggressive, Behind/Defensive).
"""

import os
import json
from typing import Dict, List, Tuple, Optional
import numpy as np


class UnsupervisedGameStateClassifier:
    """
    Discovers and classifies discrete macro game states in an unsupervised manner
    using feature clustering over time-series match telemetry.
    """

    STATE_NAMES_FALLBACK = {
        0: "Laning Phase",
        1: "Farming / Map Split",
        2: "Ahead (Aggressive)",
        3: "Behind (Defensive)"
    }

    def __init__(self, n_clusters: int = 4, random_state: int = 42):
        """
        Initialize the game state classifier.

        Args:
            n_clusters: Number of unsupervised game states to cluster (default: 4).
            random_state: Seed for reproducibility.
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.centroids: Optional[np.ndarray] = None
        self.state_labels: Dict[int, str] = dict(self.STATE_NAMES_FALLBACK)
        self.feature_means: Optional[np.ndarray] = None
        self.feature_stds: Optional[np.ndarray] = None

    @staticmethod
    def extract_features(match_data: Dict, time_seconds: int,
                         allied_team: str,
                         allied_territory_pct: float = 0.5,
                         active_allied_wards: int = 2) -> np.ndarray:
        """
        Extract an 7-dimensional normalized feature vector at a specific match moment.

        Features:
        0: Time progress (0.0 to 1.0)
        1: Net worth advantage relative to enemy (-2.0 to 2.0)
        2: Allied towers alive ratio (0.0 to 1.0)
        3: Enemy towers alive ratio (0.0 to 1.0)
        4: Tower difference (-1.0 to 1.0)
        5: Allied territory control fraction (0.0 to 1.0)
        6: Active allied observer wards (0.0 to 1.0)
        """
        is_rad = allied_team == 'radiant'

        # 1. Time progress
        t_norm = min(1.0, max(0.0, time_seconds / 3600.0))

        # 2. Net worth advantage at this minute
        gold_adv = match_data.get('radiant_gold_adv', [])
        minute = max(0, int(time_seconds // 60))
        rad_lead = 0
        if gold_adv:
            rad_lead = gold_adv[minute] if minute < len(gold_adv) else gold_adv[-1]

        allied_lead = rad_lead if is_rad else -rad_lead
        lead_norm = np.clip(allied_lead / 10000.0, -2.0, 2.0)

        # 3. Towers alive
        rad_dead = 0
        dire_dead = 0
        for obj in match_data.get('objectives', []):
            if obj.get('type') == 'building_kill' and obj.get('time', 99999) <= time_seconds:
                k = obj.get('key', '')
                if 'goodguys_tower' in k:
                    rad_dead += 1
                elif 'badguys_tower' in k:
                    dire_dead += 1

        allied_towers = max(0, 11 - (rad_dead if is_rad else dire_dead))
        enemy_towers = max(0, 11 - (dire_dead if is_rad else rad_dead))

        allied_t_norm = allied_towers / 11.0
        enemy_t_norm = enemy_towers / 11.0
        diff_t_norm = (allied_towers - enemy_towers) / 11.0

        # 4. Territory & wards
        terr_norm = np.clip(allied_territory_pct, 0.0, 1.0)
        wards_norm = np.clip(active_allied_wards / 5.0, 0.0, 1.0)

        return np.array([
            t_norm,
            lead_norm,
            allied_t_norm,
            enemy_t_norm,
            diff_t_norm,
            terr_norm,
            wards_norm
        ], dtype=np.float32)

    def fit(self, features: np.ndarray):
        """
        Fit unsupervised clusters using K-Means clustering.
        """
        if len(features) < self.n_clusters:
            # Not enough samples to cluster, initialize default heuristic centroids
            self.centroids = self._heuristic_centroids()
            return self

        # Standardize features
        self.feature_means = np.mean(features, axis=0)
        self.feature_stds = np.std(features, axis=0) + 1e-6
        norm_feat = (features - self.feature_means) / self.feature_stds

        # Run K-Means
        rng = np.random.default_rng(self.random_state)
        init_indices = rng.choice(len(features), size=self.n_clusters, replace=False)
        centroids = norm_feat[init_indices].copy()

        for _ in range(50):
            dists = np.linalg.norm(norm_feat[:, None, :] - centroids[None, :, :], axis=2)
            labels = np.argmin(dists, axis=1)

            new_centroids = np.zeros_like(centroids)
            for k in range(self.n_clusters):
                cluster_pts = norm_feat[labels == k]
                if len(cluster_pts) > 0:
                    new_centroids[k] = np.mean(cluster_pts, axis=0)
                else:
                    new_centroids[k] = centroids[k]

            if np.allclose(centroids, new_centroids, atol=1e-4):
                break
            centroids = new_centroids

        # Denormalize centroids back to original scale
        self.centroids = centroids * self.feature_stds + self.feature_means
        self._assign_semantic_labels()
        return self

    def _assign_semantic_labels(self):
        """
        Automatically label each discovered cluster based on its centroid properties.
        """
        if self.centroids is None:
            return

        for k in range(self.n_clusters):
            c = self.centroids[k]
            time_norm = c[0]
            lead = c[1]

            if time_norm < 0.25:
                # Early game, <15 min
                label = "Laning Phase"
            elif lead > 0.35:
                # Significant lead
                label = "Ahead (Aggressive Push)"
            elif lead < -0.35:
                # Significant deficit
                label = "Behind (Defensive Turtle)"
            else:
                label = "Even (Farming / Map Split)"

            self.state_labels[k] = label

    def predict(self, feature_vector: np.ndarray) -> Tuple[int, str]:
        """
        Predict the game state ID and semantic label for a given feature vector.

        Returns:
            Tuple of (state_id, state_label).
        """
        if self.centroids is None:
            self.centroids = self._heuristic_centroids()
            self._assign_semantic_labels()

        feat = feature_vector.reshape(1, -1)
        dists = np.linalg.norm(self.centroids - feat, axis=1)
        state_id = int(np.argmin(dists))
        return state_id, self.state_labels.get(state_id, f"State {state_id}")

    def _heuristic_centroids(self) -> np.ndarray:
        """Default fallback centroids representing standard MOBA phases."""
        return np.array([
            [0.10,  0.0, 1.0, 1.0,  0.0, 0.50, 0.4],  # Laning
            [0.35,  0.0, 0.8, 0.8,  0.0, 0.50, 0.5],  # Farming
            [0.55,  0.8, 0.9, 0.5,  0.4, 0.70, 0.6],  # Ahead / Aggressive
            [0.55, -0.8, 0.5, 0.9, -0.4, 0.30, 0.3],  # Behind / Defensive
        ], dtype=np.float32)

    def save(self, filepath: str):
        """Save model centroids and labels to JSON."""
        data = {
            'n_clusters': self.n_clusters,
            'centroids': self.centroids.tolist() if self.centroids is not None else None,
            'state_labels': {str(k): v for k, v in self.state_labels.items()},
            'feature_means': self.feature_means.tolist() if self.feature_means is not None else None,
            'feature_stds': self.feature_stds.tolist() if self.feature_stds is not None else None
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)

    def load(self, filepath: str):
        """Load model centroids and labels from JSON."""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.n_clusters = data['n_clusters']
        if data['centroids']:
            self.centroids = np.array(data['centroids'], dtype=np.float32)
        if data['state_labels']:
            self.state_labels = {int(k): v for k, v in data['state_labels'].items()}
        if data['feature_means']:
            self.feature_means = np.array(data['feature_means'], dtype=np.float32)
        if data['feature_stds']:
            self.feature_stds = np.array(data['feature_stds'], dtype=np.float32)
