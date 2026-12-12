"""
Unit tests for Live Production Deward Advisor.
"""

import pytest
from live_production_advisor import LiveDewardAdvisor
from vision_presence_classifier import VisionPresenceClassifier
from objective_ward_predictor import TacticalObjectivePredictor


def test_live_deward_advisor_synthetic():
    clf = VisionPresenceClassifier(device="cpu")
    obj_pred = TacticalObjectivePredictor()

    synthetic_matches = [
        {
            'match_id': 5001,
            'duration': 1800,
            'radiant_team_id': 101,
            'dire_team_id': 102,
            'players': [
                {
                    'player_slot': 0,
                    'isRadiant': True,
                    'obs_log': [{'time': 300, 'x': 85.0, 'y': 175.0, 'ehandle': 1, 'lifespan': 360}],
                    'sen_log': [],
                    'obs_left_log': [],
                    'sen_left_log': []
                }
            ],
            'objectives': []
        }
    ]

    clf.train(synthetic_matches, epochs=2)
    obj_pred.fit(synthetic_matches)

    advisor = LiveDewardAdvisor(clf, obj_pred)

    advice = advisor.get_live_advice(
        gsi_payload=synthetic_matches[0],
        all_known_wards=[],
        allied_team='radiant',
        player_hero_pos=(85.0, 175.0),
        has_sentries_in_inventory=True
    )

    assert 'macro_rotation_target' in advice
    assert 'local_micro_advice' in advice
    assert advice['macro_rotation_target']['recommended_objective'] is not None
    assert advice['local_micro_advice']['objective'] == 'Roshan Pit & Twin Gate (North)'
    assert advice['local_micro_advice']['action'] in ['DEWARD_NOW', 'SAVE_SENTRY']
