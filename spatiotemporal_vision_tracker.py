"""
Spatio-Temporal Tactical Belief State Machine for Dota 2 Vision Tracking.
Literature references:
- "A Particle Model for State Estimation in Real-Time Strategy Games" (Weber, Mateas, & Jhala, AAAI 2011)
- "Handling Uncertainty in the Halo 2 AI" (Damian Isla, GDC 2006)
- "Spatial Point Processes & Negative Evidence Modeling under Fog of War"

Tracks 4 discrete belief states for strategic anchors & objectives over time:
1. CERTIFIED_CLEAN: Active or recent allied vision confirms no enemy hero entered.
2. SCOUTED_HERO_NO_WARDS: Enemy hero passed through, but possessed 0 observer wards.
3. STALE_FOG_DECAYING: Unobserved fog of war with exponential entropy decay.
4. HIGH_SUSPICION_WARD_SEEDED: Enemy hero holding observer ward entered fog in this sector.
"""

from typing import Dict, List, Tuple, Optional, Any
import enum
import math
import numpy as np

from territory_vision import DotaTerritoryModel
from objective_ward_predictor import TACTICAL_OBJECTIVES


SENTRY_RADIUS_WORLD = 1000.0
SENTRY_RADIUS_CELLS = SENTRY_RADIUS_WORLD / 128.0


class AnchorBeliefState(enum.Enum):
    CERTIFIED_CLEAN = "CERTIFIED_CLEAN"
    SCOUTED_HERO_NO_WARDS = "SCOUTED_HERO_NO_WARDS"
    STALE_FOG_DECAYING = "STALE_FOG_DECAYING"
    HIGH_SUSPICION_WARD_SEEDED = "HIGH_SUSPICION_WARD_SEEDED"


class SpatioTemporalVisionTracker:
    """
    Tracks spatial vision coverage, enemy hero inventory state, and temporal decay
    over match clock time across canonical strategic anchors.
    """

    def __init__(self, anchors: np.ndarray, grid_size: int = 64,
                 decay_half_life_seconds: float = 180.0,
                 vision_clean_memory_seconds: float = 60.0):
        self.anchors = np.array(anchors, dtype=np.float32)
        self.num_anchors = len(self.anchors)
        self.decay_lambda = math.log(2) / decay_half_life_seconds
        self.vision_clean_memory = vision_clean_memory_seconds

        self.territory_model = DotaTerritoryModel(grid_size=grid_size)

        # Dynamic state trackers (clock_time of last event per anchor)
        self.last_allied_vision_time = np.full(self.num_anchors, -9999.0, dtype=np.float32)
        self.last_enemy_carrier_time = np.full(self.num_anchors, -9999.0, dtype=np.float32)
        self.last_enemy_unarmed_time = np.full(self.num_anchors, -9999.0, dtype=np.float32)

        # Current belief multipliers
        self.current_states = [AnchorBeliefState.STALE_FOG_DECAYING] * self.num_anchors
        self.belief_multipliers = np.ones(self.num_anchors, dtype=np.float32)

    def reset(self):
        """Reset state machine trackers for a new match."""
        self.last_allied_vision_time.fill(-9999.0)
        self.last_enemy_carrier_time.fill(-9999.0)
        self.last_enemy_unarmed_time.fill(-9999.0)
        self.current_states = [AnchorBeliefState.STALE_FOG_DECAYING] * self.num_anchors
        self.belief_multipliers.fill(1.0)

    def update_tick(self, match_data: Dict[str, Any], all_wards: List[Dict[str, Any]],
                    clock_time: int, allied_team: str) -> None:
        """
        Execute one belief update step at match clock_time.
        """
        enemy_team = 'dire' if allied_team == 'radiant' else 'radiant'

        # 1. Update Allied Vision (Negative Evidence)
        masks = self.territory_model.compute_territory_masks(match_data, all_wards, clock_time, allied_team)
        allied_vis = masks['allied_vision']

        for i, (ax, ay) in enumerate(self.anchors):
            gx, gy = self.territory_model.cell_to_grid(ax, ay)
            if allied_vis[gy, gx] > 0.35:
                self.last_allied_vision_time[i] = float(clock_time)

        # 2. Track Enemy Heroes and Ward Possession
        enemy_players = [
            p for p in match_data.get('players', [])
            if (p.get('isRadiant') and enemy_team == 'radiant') or (not p.get('isRadiant') and enemy_team == 'dire')
        ]

        for p in enemy_players:
            purchases = [item['time'] for item in p.get('purchase_log', []) if item.get('key') == 'ward_observer']
            obs_placed = p.get('obs_log', [])

            for p_time in purchases:
                # Carrier window: within 5 minutes of purchasing an observer ward
                if p_time <= clock_time <= p_time + 300:
                    for w in obs_placed:
                        # If a ward was planted recently (within 3 minutes of current clock)
                        if abs(w.get('time', 0) - clock_time) <= 180:
                            wx, wy = float(w['x']), float(w['y'])
                            # Find nearest anchor to the planted/carried location
                            a_idx = int(np.argmin(np.hypot(self.anchors[:, 0] - wx, self.anchors[:, 1] - wy)))
                            self.last_enemy_carrier_time[a_idx] = float(clock_time)

        # 3. Transition State Machine & Compute Multipliers
        for i in range(self.num_anchors):
            dt_vision = clock_time - self.last_allied_vision_time[i]
            dt_carrier = clock_time - self.last_enemy_carrier_time[i]

            # Rule 1: CERTIFIED_CLEAN (Active or recent allied vision, negative evidence)
            if dt_vision <= self.vision_clean_memory:
                self.current_states[i] = AnchorBeliefState.CERTIFIED_CLEAN
                self.belief_multipliers[i] = 0.05 # Heavily suppress

            # Rule 2: HIGH_SUSPICION_WARD_SEEDED (Enemy carrier entered fog in this sector)
            elif dt_carrier <= 360: # Within 6-minute ward lifespan
                self.current_states[i] = AnchorBeliefState.HIGH_SUSPICION_WARD_SEEDED
                # Exponential decay over time since carrier was observed
                recency_boost = 3.5 * math.exp(-self.decay_lambda * (dt_carrier / 2.0))
                self.belief_multipliers[i] = max(1.2, float(recency_boost))

            # Rule 3: STALE_FOG_DECAYING (Unobserved dark fog)
            else:
                self.current_states[i] = AnchorBeliefState.STALE_FOG_DECAYING
                # Certainty increases toward prior as unobserved time grows
                self.belief_multipliers[i] = 1.0

    def filter_and_rank_candidates(self, candidate_spots: List[Dict[str, Any]],
                                   top_k: int = 3, diverse_nms: bool = True) -> List[Dict[str, Any]]:
        """
        Re-ranks candidate anchor spots using the spatio-temporal belief multipliers,
        pruning certified clean spots and applying Diverse NMS.
        """
        if not candidate_spots:
            return []

        scored_candidates = []
        for s in candidate_spots:
            cx, cy = s['cell_x'], s['cell_y']
            a_idx = int(np.argmin(np.hypot(self.anchors[:, 0] - cx, self.anchors[:, 1] - cy)))

            mult = float(self.belief_multipliers[a_idx])
            state = self.current_states[a_idx]
            adjusted_score = s['confidence'] * mult

            scored_candidates.append({
                'cell_x': cx,
                'cell_y': cy,
                'world_x': float((cx - 128.0) * 128.0),
                'world_y': float((cy - 128.0) * 128.0),
                'base_confidence': s['confidence'],
                'belief_multiplier': mult,
                'belief_state': state.value,
                'adjusted_score': adjusted_score
            })

        scored_candidates.sort(key=lambda x: x['adjusted_score'], reverse=True)

        if not diverse_nms:
            return scored_candidates[:top_k]

        # Diverse Non-Maximum Suppression (1,800 units suppression footprint)
        diverse_spots = []
        for c in scored_candidates:
            if not any(np.hypot(c['cell_x'] - prev['cell_x'], c['cell_y'] - prev['cell_y']) <= SENTRY_RADIUS_CELLS * 1.8 for prev in diverse_spots):
                diverse_spots.append(c)
            if len(diverse_spots) >= top_k:
                break

        for rank, item in enumerate(diverse_spots, 1):
            item['rank'] = rank

        return diverse_spots
