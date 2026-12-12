"""
Unsupervised Team Profiler for Dota 2.
Extracts tactical style vectors and clusters teams into strategic archetypes
(e.g., Deep Jungle Invaders, Vision Deniers, Conservative Farmers).
Replaces brittle categorical team ID embeddings with rich continuous style vectors.
"""

from typing import Dict, List, Tuple, Optional
import os
import json
import numpy as np


class TeamStyleProfiler:
    """
    Profiles team-level warding habits and strategic styles from historical matches.
    Produces an 8-dimensional normalized style vector for any team.
    """

    STYLE_DIM = 8

    ARCHETYPE_NAMES_FALLBACK = {
        0: "Conservative Cliff Warders",
        1: "Aggressive Jungle Invaders",
        2: "High-Investment Vision Deniers",
        3: "Stealth & Survival Specialists"
    }

    def __init__(self, n_archetypes: int = 4):
        self.n_archetypes = n_archetypes
        self.team_profiles: Dict[str, np.ndarray] = {}
        self.archetype_centroids: Optional[np.ndarray] = None
        self.archetype_labels: Dict[int, str] = dict(self.ARCHETYPE_NAMES_FALLBACK)
        self.global_mean_profile = np.array([
            0.50,  # avg_ward_depth (normalized 0 to 1)
            0.50,  # sentry_to_obs_ratio (0.5 = ~1.2 ratio)
            0.65,  # avg_ward_lifespan (~230s / 360s)
            0.25,  # deward_rate (~25%)
            0.50,  # spatial_spread (entropy/variance)
            0.40,  # river_cross_ratio (40% across river)
            0.35,  # early_ward_ratio (35% in first 10 min)
            0.50   # tempo_kill_pace (~0.7 kills/min)
        ], dtype=np.float32)

    def extract_team_features_from_matches(self, team_id: str, match_data_list: List[Dict],
                                           api) -> np.ndarray:
        """
        Extract an 8-dimensional tactical style vector for a team across their historical matches.
        """
        team_key = str(team_id)
        team_obs_wards: List[Dict] = []
        team_sen_count = 0
        total_kills = 0
        total_duration_sec = 0

        for m in match_data_list:
            rad_id = str(m.get('radiant_team_id') or 'Radiant')
            dire_id = str(m.get('dire_team_id') or 'Dire')

            side = None
            if rad_id == team_key:
                side = 'radiant'
            elif dire_id == team_key:
                side = 'dire'

            if not side:
                continue

            all_wards = api.extract_ward_data(m)
            for w in all_wards:
                if w.get('team') == side:
                    if w.get('type') == 'observer':
                        team_obs_wards.append(w)
                    elif w.get('type') == 'sentry':
                        team_sen_count += 1

            # Kill tempo
            dur = m.get('duration', 2400)
            total_duration_sec += dur
            is_rad = side == 'radiant'
            m_kills = sum(
                sum(1 for _ in p.get('kills_log', []))
                for p in m.get('players', [])
                if ((p.get('player_slot', 0) & 128) == 0) == is_rad
            )
            total_kills += m_kills

        if not team_obs_wards:
            return self.global_mean_profile.copy()

        # 1. Average Ward Depth (distance from own Ancient in cell units / 120 max)
        depths = []
        river_cross_count = 0
        lifespans = []
        dewarded_count = 0
        early_count = 0
        coords = []

        for w in team_obs_wards:
            wx, wy = w.get('x', 128.0), w.get('y', 128.0)
            coords.append([wx, wy])

            team_side = w.get('team', 'radiant')
            anc_x, anc_y = (82.2, 86.4) if team_side == 'radiant' else (171.0, 167.1)
            dist_from_base = np.hypot(wx - anc_x, wy - anc_y)
            depths.append(dist_from_base)

            # River crossing: line from (54, 202) to (202, 54) -> x + y = 256
            # Radiant side: x + y < 256; Dire side: x + y > 256
            if team_side == 'radiant' and (wx + wy) > 256:
                river_cross_count += 1
            elif team_side == 'dire' and (wx + wy) < 256:
                river_cross_count += 1

            if w.get('lifespan') is not None:
                lifespans.append(w['lifespan'])
            if w.get('dewarded'):
                dewarded_count += 1
            if w.get('time', 0) <= 600:
                early_count += 1

        n_obs = len(team_obs_wards)
        avg_depth = np.clip(np.mean(depths) / 80.0, 0.0, 1.0) if depths else 0.5
        sentry_ratio = np.clip((team_sen_count / max(1, n_obs)) / 2.0, 0.0, 1.0)
        avg_life = np.clip(np.mean(lifespans) / 360.0, 0.0, 1.0) if lifespans else 0.65
        dew_rate = np.clip(dewarded_count / max(1, n_obs), 0.0, 1.0)

        # Spatial spread (standard deviation of ward coordinates)
        coords_arr = np.array(coords)
        std_spread = np.mean(np.std(coords_arr, axis=0)) if len(coords_arr) > 1 else 15.0
        norm_spread = np.clip(std_spread / 35.0, 0.0, 1.0)

        river_cross_pct = np.clip(river_cross_count / max(1, n_obs), 0.0, 1.0)
        early_ratio = np.clip(early_count / max(1, n_obs), 0.0, 1.0)

        kills_per_min = (total_kills / (total_duration_sec / 60.0)) if total_duration_sec > 0 else 0.7
        norm_tempo = np.clip(kills_per_min / 1.5, 0.0, 1.0)

        return np.array([
            float(avg_depth),
            float(sentry_ratio),
            float(avg_life),
            float(dew_rate),
            float(norm_spread),
            float(river_cross_pct),
            float(early_ratio),
            float(norm_tempo)
        ], dtype=np.float32)

    def fit_team_profiles(self, match_data_list: List[Dict], api):
        """
        Extract profiles for all unique teams found in matches and cluster into archetypes.
        """
        all_team_ids = set()
        for m in match_data_list:
            if m.get('radiant_team_id'):
                all_team_ids.add(str(m['radiant_team_id']))
            if m.get('dire_team_id'):
                all_team_ids.add(str(m['dire_team_id']))

        profiles_list = []
        for tid in all_team_ids:
            prof = self.extract_team_features_from_matches(tid, match_data_list, api)
            self.team_profiles[tid] = prof
            profiles_list.append(prof)

        if profiles_list:
            self.global_mean_profile = np.mean(profiles_list, axis=0)

        # Cluster into archetypes
        if len(profiles_list) >= self.n_archetypes:
            profiles_arr = np.array(profiles_list)
            rng = np.random.default_rng(42)
            init_idx = rng.choice(len(profiles_arr), size=self.n_archetypes, replace=False)
            centroids = profiles_arr[init_idx].copy()

            for _ in range(30):
                dists = np.linalg.norm(profiles_arr[:, None, :] - centroids[None, :, :], axis=2)
                labels = np.argmin(dists, axis=1)

                new_c = np.zeros_like(centroids)
                for k in range(self.n_archetypes):
                    pts = profiles_arr[labels == k]
                    new_c[k] = np.mean(pts, axis=0) if len(pts) > 0 else centroids[k]
                centroids = new_c

            self.archetype_centroids = centroids
            self._label_archetypes()

    def _label_archetypes(self):
        """Assign intuitive tactical labels to the discovered team archetypes."""
        if self.archetype_centroids is None:
            return

        for k in range(self.n_archetypes):
            c = self.archetype_centroids[k]
            depth = c[0]
            sentry_rat = c[1]
            dew_rate = c[3]
            river = c[5]

            if depth > 0.55 or river > 0.45:
                label = "Aggressive Deep Invaders"
            elif sentry_rat > 0.55:
                label = "High-Resource Vision Deniers"
            elif dew_rate < 0.20:
                label = "Stealth Spot Specialists"
            else:
                label = "Conservative Defensive Warders"

            self.archetype_labels[k] = label

    def get_team_profile(self, team_id: str) -> np.ndarray:
        """
        Get the 8D style vector for a team.
        If the team is unseen/unknown, smoothly defaults to the global mean profile.
        """
        team_key = str(team_id)
        return self.team_profiles.get(team_key, self.global_mean_profile).copy()

    def get_team_archetype(self, team_id: str) -> Tuple[int, str]:
        """
        Classify a team into their strategic archetype.
        """
        prof = self.get_team_profile(team_id)
        if self.archetype_centroids is None:
            return 0, self.archetype_labels.get(0, "Standard")

        dists = np.linalg.norm(self.archetype_centroids - prof.reshape(1, -1), axis=1)
        k = int(np.argmin(dists))
        return k, self.archetype_labels.get(k, f"Archetype {k}")
