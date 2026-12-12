"""
Unit tests for the Candidate Anchor Predictor (Iteration 1 of 70% research branch).
"""

import pytest
import numpy as np
import torch
from candidate_anchor_predictor import CandidateAnchorPredictor, AnchorScoringNet


def test_anchor_scoring_net():
    net = AnchorScoringNet(in_ctx=31, num_anchors=20)
    ctx = torch.randn(4, 31)
    terr = torch.ones(4, 20)

    scores = net(ctx, terr)
    assert scores.shape == (4, 20)


def test_candidate_anchor_predictor_synthetic():
    predictor = CandidateAnchorPredictor(num_anchors=10, cluster_threshold_cells=6.0, device="cpu")

    # Synthetic matches
    synthetic_matches = []
    for mid in [1001, 1002, 1003]:
        m = {
            'match_id': mid,
            'duration': 1800,
            'radiant_team_id': 101,
            'dire_team_id': 102,
            'players': [
                {
                    'player_slot': 0,
                    'isRadiant': True,
                    'obs_log': [{'time': 100, 'x': 110.0, 'y': 170.0, 'ehandle': 1}],
                    'sen_log': [],
                    'obs_left_log': [],
                    'sen_left_log': []
                },
                {
                    'player_slot': 128,
                    'isRadiant': False,
                    'obs_log': [{'time': 200, 'x': 160.0, 'y': 90.0, 'ehandle': 2}],
                    'sen_log': [],
                    'obs_left_log': [],
                    'sen_left_log': []
                }
            ],
            'objectives': []
        }
        synthetic_matches.append(m)

    loss = predictor.train(synthetic_matches, epochs=3, lr=1e-3)
    assert isinstance(loss, float)
    assert predictor.anchors is not None

    # Predict
    top_spots = predictor.predict_top_anchors(
        match_data=synthetic_matches[0],
        all_wards=predictor.api.extract_ward_data(synthetic_matches[0]),
        time_seconds=300,
        allied_team='radiant',
        top_k=3
    )
    assert len(top_spots) <= 3
    if top_spots:
        assert 'cell_x' in top_spots[0]
        assert 'cell_y' in top_spots[0]
        assert 'confidence' in top_spots[0]
