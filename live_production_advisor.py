"""
Production Live Tactical Deward Advisor:
Demonstrates how the prediction and presence pipeline operates in real-time
with live Dota 2 Game State Integration (GSI) telemetry.

Supports two primary production modes:
1. Macro-Navigation: "Where on the map should I go to deward?" (Global Ranking)
2. Micro-Assistance: "I am currently at X, which exact cliff should I sentry?" (Local Spot)
"""

from typing import Dict, List, Tuple, Optional
import numpy as np

from vision_presence_classifier import VisionPresenceClassifier
from objective_ward_predictor import TacticalObjectivePredictor, TACTICAL_OBJECTIVES
from candidate_anchor_predictor import CandidateAnchorPredictor


class LiveDewardAdvisor:
    """
    Production real-time tactical dewarding advisor for live GSI.
    """
    def __init__(self, presence_classifier: VisionPresenceClassifier,
                 objective_predictor: TacticalObjectivePredictor):
        self.presence_clf = presence_classifier
        self.obj_pred = objective_predictor

    def get_live_advice(self, gsi_payload: Dict, all_known_wards: List[Dict],
                        allied_team: str, player_hero_pos: Optional[Tuple[float, float]] = None,
                        has_sentries_in_inventory: bool = True) -> Dict:
        """
        Process live GSI payload and return production HUD advice.

        Args:
            gsi_payload: Live Valve GSI JSON payload.
            all_known_wards: List of allied observer/sentry wards currently standing.
            allied_team: 'radiant' or 'dire'.
            player_hero_pos: (cell_x, cell_y) of player's hero, or None.
            has_sentries_in_inventory: True if player holds sentry wards.

        Returns:
            Structured production recommendation dictionary.
        """
        clock_time = int(gsi_payload.get('map', {}).get('clock_time', 0))

        # 1. Macro-Navigation: Rank all 8 objectives by P(Vision)
        macro_rankings = []
        for obj_name, (ox, oy, r) in TACTICAL_OBJECTIVES.items():
            prob = self.presence_clf.predict_presence_probability(
                gsi_payload, all_known_wards, clock_time, allied_team, obj_name
            )
            macro_rankings.append({
                'objective': obj_name,
                'center_world': (float((ox - 128.0) * 128.0), float((oy - 128.0) * 128.0)),
                'p_vision': float(prob)
            })

        macro_rankings.sort(key=lambda x: x['p_vision'], reverse=True)
        top_macro_target = macro_rankings[0]

        # 2. Micro-Assistance: Check if player is near any tactical objective
        local_advice = None
        if player_hero_pos is not None:
            hx, hy = player_hero_pos
            for obj_name, (ox, oy, r) in TACTICAL_OBJECTIVES.items():
                dist = np.hypot(hx - ox, hy - oy)
                if dist <= r:
                    # Player is inside this objective
                    p_vis = self.presence_clf.predict_presence_probability(
                        gsi_payload, all_known_wards, clock_time, allied_team, obj_name
                    )
                    top_spots = self.obj_pred.predict_objective_sentries(obj_name, top_k=3)

                    if p_vis >= 0.55:
                        action = "DEWARD_NOW"
                        msg = f"HIGH ENEMY VISION PROBABILITY ({p_vis*100:.0f}%). Plant Sentry on recommended cliff."
                    else:
                        action = "SAVE_SENTRY"
                        msg = f"Vision unlikely in this sector ({p_vis*100:.0f}%). Save your sentry."

                    local_advice = {
                        'objective': obj_name,
                        'player_distance_units': float(dist * 128.0),
                        'p_vision': float(p_vis),
                        'action': action,
                        'hud_message': msg,
                        'recommended_spots': top_spots
                    }
                    break

        # 3. Formulate Production Response
        response = {
            'time_seconds': clock_time,
            'allied_team': allied_team,
            'has_sentries': has_sentries_in_inventory,
            'macro_rotation_target': {
                'recommended_objective': top_macro_target['objective'],
                'p_vision': top_macro_target['p_vision'],
                'hud_callout': f"Optimal Dewarding Target: Rotate to {top_macro_target['objective']} ({top_macro_target['p_vision']*100:.0f}% chance of enemy vision).",
                'destination_world_coords': top_macro_target['center_world'],
                'top_sentries_at_destination': self.obj_pred.predict_objective_sentries(top_macro_target['objective'], top_k=3)
            },
            'local_micro_advice': local_advice
        }
        return response
