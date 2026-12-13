"""
Unified Master Production Advisor for Dota 2 Helper:
Combines all researched systems into an optimal real-time decision engine:
1. Spatio-Temporal Belief State Machine (Negative Vision Memory & Enemy Carrier Tracking)
2. Vision Presence Classifier (Calibrated P(Vision) Filter)
3. Data-Driven K=11 Unsupervised Objective Catalog (Patch 7.42a)
4. Candidate Anchor Predictor with Living Tower Distance Prior & Diverse NMS

Delivers two clear operational answers:
A. Local: "There is a ward here, place sentry at X" OR "No ward here, save your sentry."
B. Macro: "There is no ward here, but high chance of a ward at Y. Rotate to Y."
"""

from typing import Dict, List, Tuple, Optional, Any
import math
import numpy as np

from territory_vision import DotaTerritoryModel
from spatiotemporal_vision_tracker import SpatioTemporalVisionTracker, AnchorBeliefState
from vision_presence_classifier import VisionPresenceClassifier
from unsupervised_objective_catalog import UnsupervisedObjectiveCatalog, SENTRY_RADIUS_CELLS
from candidate_anchor_predictor import CandidateAnchorPredictor


class UnifiedProductionAdvisor:
    """
    Master Production Tactical Advisor integrating State Machine, Presence Filter,
    K=11 Objective Catalog, and Diverse Anchor Selection.
    """

    def __init__(self, objective_catalog: UnsupervisedObjectiveCatalog,
                 presence_classifier: VisionPresenceClassifier,
                 anchor_predictor: CandidateAnchorPredictor):
        self.catalog = objective_catalog
        self.presence_clf = presence_classifier
        self.anchor_pred = anchor_predictor
        self.territory_model = DotaTerritoryModel(grid_size=64)

        # Initialize Spatio-Temporal Tracker across catalog cliff anchors
        all_cliffs = []
        for obj in self.catalog.objectives.values():
            for c in obj.get('cliffs', []):
                all_cliffs.append([c['cell_x'], c['cell_y']])
        if not all_cliffs:
            all_cliffs = self.anchor_pred.anchors if self.anchor_pred.anchors is not None else np.zeros((45, 2))

        self.tracker = SpatioTemporalVisionTracker(anchors=np.array(all_cliffs, dtype=np.float32))

    def reset(self):
        """Reset match tracking."""
        self.tracker.reset()

    def advise(self, match_data: Dict[str, Any], all_known_wards: List[Dict[str, Any]],
               clock_time: int, allied_team: str,
               player_pos: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
        """
        Produce real-time tactical dewarding advice for Dota 2 Helper HUD.

        Args:
            match_data: Live GSI payload or match replay object.
            all_known_wards: List of active allied and discovered wards.
            clock_time: Match clock in seconds.
            allied_team: 'radiant' or 'dire'.
            player_pos: (cell_x, cell_y) of player's hero, or None.

        Returns:
            Comprehensive structured production advice dictionary.
        """
        # 1. Update Spatio-Temporal State Machine
        self.tracker.update_tick(match_data, all_known_wards, clock_time, allied_team)

        # 2. Evaluate P(Vision) and State Machine multipliers across all 11 objectives
        objective_evaluations = []
        for name, obj in self.catalog.objectives.items():
            cx, cy = obj['center_cell']
            p_vis = self.presence_clf.predict_presence_probability(
                match_data, all_known_wards, clock_time, allied_team, name
            )

            # Check state machine status of cliffs in this objective
            cliffs = obj.get('cliffs', [])
            cliffs_formatted = []
            for c in cliffs:
                cliffs_formatted.append({
                    'cell_x': c['cell_x'],
                    'cell_y': c['cell_y'],
                    'confidence': 1.0 / c['rank']
                })

            # Filter cliffs with state machine
            ranked_cliffs = self.tracker.filter_and_rank_candidates(
                cliffs_formatted, top_k=3, diverse_nms=False
            )

            # Check if majority of cliffs in this objective are certified clean
            is_clean = any(c.get('belief_state') == AnchorBeliefState.CERTIFIED_CLEAN.value for c in ranked_cliffs) if ranked_cliffs else False
            has_carrier = any(c.get('belief_state') == AnchorBeliefState.HIGH_SUSPICION_WARD_SEEDED.value for c in ranked_cliffs) if ranked_cliffs else False

            # Modulate P(Vision) with State Machine negative/positive evidence
            if is_clean:
                p_vis_adj = p_vis * 0.15 # Heavily discounted (clean area)
            elif has_carrier:
                p_vis_adj = min(0.98, p_vis * 2.2) # Heavily boosted (enemy carrier spotted)
            else:
                p_vis_adj = p_vis

            objective_evaluations.append({
                'name': name,
                'center_cell': (cx, cy),
                'center_world': obj['center_world'],
                'radius_cells': obj['radius_cells'],
                'radius_world': obj['radius_world'],
                'p_vision': float(p_vis_adj),
                'raw_p_vision': float(p_vis),
                'is_clean': is_clean,
                'has_carrier': has_carrier,
                'cliffs': ranked_cliffs
            })

        # Sort objectives by adjusted P(Vision) for Macro Navigation
        objective_evaluations.sort(key=lambda x: x['p_vision'], reverse=True)
        top_macro_obj = objective_evaluations[0]

        # 3. Local Decision Logic (Where the player currently is)
        local_decision = None
        current_obj = None

        if player_pos is not None:
            px, py = player_pos
            # Find which objective the player is currently inside
            for obj in objective_evaluations:
                ox, oy = obj['center_cell']
                dist_cells = math.hypot(px - ox, py - oy)
                if dist_cells <= obj['radius_cells']:
                    current_obj = obj
                    break

        if current_obj is not None:
            p_local = current_obj['p_vision']
            obj_name = current_obj['name']
            best_cliff = current_obj['cliffs'][0] if current_obj['cliffs'] else None
            top3_cliffs = current_obj['cliffs'][:3] if current_obj['cliffs'] else []

            if p_local >= 0.48:
                action = "DEWARD_NOW"
                status = "WARD_HERE"
                msg = f"There is an enemy ward here ({p_local*100:.0f}% confidence). Place sentry at {best_cliff['world_x']:.0f}, {best_cliff['world_y']:.0f}."
            else:
                action = "SAVE_SENTRY"
                status = "NO_WARD_HERE"
                msg = f"No ward here ({100-p_local*100:.0f}% confidence). Save your sentry."

            local_decision = {
                'current_objective': obj_name,
                'status': status,
                'action': action,
                'p_vision': p_local,
                'hud_message': msg,
                'best_cliff': best_cliff,
                'top_cliffs': top3_cliffs
            }
        else:
            local_decision = {
                'current_objective': "Open Lane / Transit",
                'status': "NO_OBJECTIVE_NEARBY",
                'action': "ROTATE_TO_MACRO_TARGET",
                'p_vision': 0.10,
                'hud_message': "You are in an open lane. Rotate to contested target.",
                'best_cliff': None,
                'top_cliffs': []
            }

        # 4. Macro Rotation Guidance ("Rotate to Y because there are high chances")
        macro_guidance = {
            'target_objective': top_macro_obj['name'],
            'p_vision': top_macro_obj['p_vision'],
            'destination_world': top_macro_obj['center_world'],
            'destination_cliffs': top_macro_obj['cliffs'][:3],
            'hud_callout': f"High chance of a ward at {top_macro_obj['name']} ({top_macro_obj['p_vision']*100:.0f}%). Rotate to {top_macro_obj['name']} to deward."
        }

        return {
            'clock_time': clock_time,
            'allied_team': allied_team,
            'local_decision': local_decision,
            'macro_guidance': macro_guidance,
            'all_objectives_ranked': [
                {'name': o['name'], 'p_vision': o['p_vision'], 'world': o['center_world']}
                for o in objective_evaluations[:5]
            ]
        }
