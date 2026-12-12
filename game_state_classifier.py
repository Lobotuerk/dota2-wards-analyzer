"""
Unsupervised game state classifier for Dota 2.
Clusters in-game telemetry into tactical states (Laning, Farming, Ahead/Aggressive, Behind/Defensive).
Strictly uses only GSI-compliant data observable from a live player perspective.
"""

import os
import json
from typing import Dict, List, Tuple, Optional
import numpy as np


class UnsupervisedGameStateClassifier:
    """
    Discovers and classifies discrete macro game states in an unsupervised manner
    using strictly GSI-compliant telemetry observable by a live game client.
    Does NOT rely on omniscient/replay-only metrics (e.g. enemy net worth advantage).
    """

    STATE_NAMES_FALLBACK = {
        0: "Laning Phase",
        1: "Farming / Map Split",
        2: "Ahead (Aggressive Push)",
        3: "Behind (Defensive Turtle)"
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
        Extract a 7-dimensional normalized feature vector strictly using GSI-observable data.

        All features correspond to data points sent by Dota 2 GSI ('map', 'buildings', 'minimap'):
        0: Time progress (clock_time / 3600.0) -> from GSI 'map.clock_time'
        1: Kill score differential ((allied_kills - enemy_kills) / 15.0) -> from GSI 'map.radiant_score' & 'map.dire_score'
        2: Allied towers alive ratio (allied_towers / 11.0) -> from GSI 'buildings'
        3: Enemy towers alive ratio (enemy_towers / 11.0) -> from GSI 'buildings'
        4: Tower difference ((allied - enemy) / 11.0) -> from GSI 'buildings'
        5: Allied territory control fraction (from territory model using allied towers & wards)
        6: Active allied observer wards (from GSI 'minimap')
        """
        is_rad = allied_team == 'radiant'

        # 1. Clock time progress (GSI: map.clock_time)
        t_norm = min(1.0, max(0.0, time_seconds / 3600.0))

        # 2. Kill score differential (GSI: map.radiant_score - map.dire_score)
        # In replay training data, compute from players' kills_log up to time_seconds
        rad_kills = 0
        dire_kills = 0
        for p in match_data.get('players', []):
            p_kills = sum(1 for k in p.get('kills_log', []) if k.get('time', 99999) <= time_seconds)
            is_p_rad = p.get('isRadiant')
            if is_p_rad is None:
                is_p_rad = (p.get('player_slot', 0) & 128) == 0
            if is_p_rad:
                rad_kills += p_kills
            else:
                dire_kills += p_kills

        allied_kills = rad_kills if is_rad else dire_kills
        enemy_kills = dire_kills if is_rad else rad_kills
        kill_diff = allied_kills - enemy_kills
        kill_diff_norm = np.clip(kill_diff / 15.0, -2.0, 2.0)

        # 3. Towers alive (GSI: buildings.radiant and buildings.dire health > 0)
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

        # 4. Territory & active wards (computed from GSI-visible buildings + minimap allied wards)
        terr_norm = np.clip(allied_territory_pct, 0.0, 1.0)
        wards_norm = np.clip(active_allied_wards / 5.0, 0.0, 1.0)

        return np.array([
            t_norm,
            kill_diff_norm,
            allied_t_norm,
            enemy_t_norm,
            diff_t_norm,
            terr_norm,
            wards_norm
        ], dtype=np.float32)

    @classmethod
    def extract_features_from_gsi(cls, gsi_payload: Dict,
                                  allied_territory_pct: float = 0.5,
                                  active_allied_wards: int = 2) -> np.ndarray:
        """
        Extract the 7D normalized feature vector directly from a live Dota 2 GSI JSON payload.
        Strictly uses only live GSI-exposed data (map, player, buildings, minimap).
        """
        map_info = gsi_payload.get('map', {})
        clock_time = map_info.get('clock_time', 0)
        t_norm = min(1.0, max(0.0, clock_time / 3600.0))

        allied_team = gsi_payload.get('player', {}).get('team_name', 'radiant').lower()
        is_rad = allied_team == 'radiant'

        rad_score = map_info.get('radiant_score', 0)
        dire_score = map_info.get('dire_score', 0)
        kill_diff = (rad_score - dire_score) if is_rad else (dire_score - rad_score)
        kill_diff_norm = np.clip(kill_diff / 15.0, -2.0, 2.0)

        # Count alive towers from GSI buildings block (health > 0)
        buildings = gsi_payload.get('buildings', {})
        rad_buildings = buildings.get('radiant', {})
        dire_buildings = buildings.get('dire', {})

        rad_towers = sum(1 for k, v in rad_buildings.items() if 'tower' in k and v.get('health', 0) > 0)
        dire_towers = sum(1 for k, v in dire_buildings.items() if 'tower' in k and v.get('health', 0) > 0)

        # Default fallback if buildings block not active
        if not rad_buildings and not dire_buildings:
            rad_towers = 11
            dire_towers = 11

        allied_t = rad_towers if is_rad else dire_towers
        enemy_t = dire_towers if is_rad else rad_towers

        allied_t_norm = allied_t / 11.0
        enemy_t_norm = enemy_t / 11.0
        diff_t_norm = (allied_t - enemy_t) / 11.0

        terr_norm = np.clip(allied_territory_pct, 0.0, 1.0)
        wards_norm = np.clip(active_allied_wards / 5.0, 0.0, 1.0)

        return np.array([
            t_norm,
            kill_diff_norm,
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
            self.centroids = self._heuristic_centroids()
            self._assign_semantic_labels()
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
        Automatically label each discovered cluster based on GSI-observable properties.
        """
        if self.centroids is None:
            return

        for k in range(self.n_clusters):
            c = self.centroids[k]
            time_norm = c[0]
            kill_diff = c[1]
            tower_diff = c[4]

            if time_norm < 0.25 and abs(tower_diff) < 0.2:
                label = "Laning Phase"
            elif tower_diff > 0.18 or kill_diff > 0.4:
                label = "Ahead (Aggressive Push)"
            elif tower_diff < -0.18 or kill_diff < -0.4:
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
        """Default fallback centroids representing standard MOBA phases using GSI-compliant features."""
        return np.array([
            [0.10,  0.0, 1.0, 1.0,  0.0, 0.50, 0.4],  # Laning
            [0.35,  0.0, 0.8, 0.8,  0.0, 0.50, 0.5],  # Farming / Map Split
            [0.55,  0.8, 0.9, 0.5,  0.4, 0.70, 0.6],  # Ahead / Aggressive (positive kill diff & tower diff)
            [0.55, -0.8, 0.5, 0.9, -0.4, 0.30, 0.3],  # Behind / Defensive (negative kill diff & tower diff)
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
