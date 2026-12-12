"""
Unit tests for the Tactical Objective-Targeted Ward Predictor.
"""

import pytest
from objective_ward_predictor import TacticalObjectivePredictor, TACTICAL_OBJECTIVES


def test_tactical_objective_predictor_synthetic():
    pred = TacticalObjectivePredictor()

    synthetic_matches = []
    for mid in [2001, 2002]:
        m = {
            'match_id': mid,
            'duration': 1800,
            'radiant_team_id': 101,
            'dire_team_id': 102,
            'players': [
                {
                    'player_slot': 0,
                    'isRadiant': True,
                    'obs_log': [
                        {'time': 300, 'x': 85.0, 'y': 175.0, 'ehandle': 1},
                        {'time': 400, 'x': 86.0, 'y': 174.0, 'ehandle': 2},
                        {'time': 500, 'x': 84.5, 'y': 175.5, 'ehandle': 3},
                        {'time': 600, 'x': 85.2, 'y': 174.8, 'ehandle': 4},
                    ],
                    'sen_log': [],
                    'obs_left_log': [],
                    'sen_left_log': []
                }
            ],
            'objectives': []
        }
        synthetic_matches.append(m)

    pred.fit(synthetic_matches)
    assert 'Roshan Pit & Twin Gate (North)' in pred.objective_anchors

    spots = pred.predict_objective_sentries('Roshan Pit & Twin Gate (North)', top_k=3)
    assert len(spots) >= 1
    assert 'cell_x' in spots[0]
    assert 'cell_y' in spots[0]
    assert spots[0]['objective'] == 'Roshan Pit & Twin Gate (North)'

    active_obj = pred.infer_active_objective(synthetic_matches[0], time_seconds=300, allied_team='radiant')
    assert isinstance(active_obj, str)
