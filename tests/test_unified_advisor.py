"""
Unit tests for the Unified Master Production Advisor.
"""

import pytest
import numpy as np
from unified_production_advisor import UnifiedProductionAdvisor
from unsupervised_objective_catalog import UnsupervisedObjectiveCatalog
from vision_presence_classifier import VisionPresenceClassifier
from candidate_anchor_predictor import CandidateAnchorPredictor


def test_unified_production_advisor_synthetic():
    catalog = UnsupervisedObjectiveCatalog(k_clusters=2)
    clf = VisionPresenceClassifier(device="cpu")
    anchor_pred = CandidateAnchorPredictor(num_anchors=5, device="cpu")

    synthetic_matches = [
        {
            'match_id': 7001,
            'duration': 1800,
            'radiant_team_id': 101,
            'dire_team_id': 102,
            'players': [
                {
                    'player_slot': 0,
                    'isRadiant': True,
                    'obs_log': [
                        {'time': 300, 'x': 85.0, 'y': 175.0, 'ehandle': 1, 'lifespan': 360},
                        {'time': 400, 'x': 86.0, 'y': 174.0, 'ehandle': 2, 'lifespan': 360},
                        {'time': 500, 'x': 162.0, 'y': 140.0, 'ehandle': 3, 'lifespan': 360},
                        {'time': 600, 'x': 163.0, 'y': 139.0, 'ehandle': 4, 'lifespan': 360}
                    ],
                    'sen_log': [],
                    'obs_left_log': [],
                    'sen_left_log': []
                }
            ],
            'objectives': []
        }
    ]

    catalog.fit(synthetic_matches)
    clf.train(synthetic_matches, epochs=2)
    anchor_pred.train(synthetic_matches, epochs=2)

    advisor = UnifiedProductionAdvisor(catalog, clf, anchor_pred)

    advice = advisor.advise(
        match_data=synthetic_matches[0],
        all_known_wards=[],
        clock_time=300,
        allied_team='radiant',
        player_pos=(85.0, 175.0)
    )

    assert 'local_decision' in advice
    assert 'macro_guidance' in advice
    assert advice['local_decision']['status'] in ['WARD_HERE', 'NO_WARD_HERE', 'NO_OBJECTIVE_NEARBY']
    assert advice['macro_guidance']['target_objective'] is not None
    assert 'destination_world' in advice['macro_guidance']
