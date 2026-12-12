"""
Unit tests for the Deward Efficiency & Validation Engine.
"""

import pytest
from deward_efficiency_validator import evaluate_deward_validation
from objective_ward_predictor import TacticalObjectivePredictor


def test_deward_validation_synthetic():
    pred = TacticalObjectivePredictor()

    synthetic_matches = [
        {
            'match_id': 3001,
            'duration': 1800,
            'radiant_team_id': 101,
            'dire_team_id': 102,
            'players': [
                {
                    'player_slot': 0,
                    'isRadiant': True,
                    'obs_log': [
                        {'time': 300, 'x': 85.0, 'y': 175.0, 'ehandle': 1, 'lifespan': 360},
                        {'time': 700, 'x': 162.0, 'y': 140.0, 'ehandle': 2, 'lifespan': 360}
                    ],
                    'sen_log': [],
                    'obs_left_log': [],
                    'sen_left_log': []
                }
            ],
            'objectives': []
        }
    ]

    pred.fit(synthetic_matches)
    from opendota_api import OpenDotaAPI
    api = OpenDotaAPI()

    res = evaluate_deward_validation(synthetic_matches, pred, api, sample_interval_seconds=300)
    assert 'total_evaluations' in res
    assert 'top1' in res
    assert 'top3' in res
    assert 'hits' in res['top1']
    assert 'empty' in res['top1']
    assert 'conditional_precision' in res['top1']
