"""
Unit tests for Vision Presence Classifier.
"""

import pytest
import torch
from vision_presence_classifier import VisionPresenceClassifier, VisionPresenceNet


def test_presence_net_shape():
    net = VisionPresenceNet(in_dim=13)
    x = torch.randn(4, 13)
    out = net(x)
    assert out.shape == (4,)
    assert (out >= 0.0).all() and (out <= 1.0).all()


def test_presence_classifier_synthetic():
    clf = VisionPresenceClassifier(device="cpu")

    synthetic_matches = [
        {
            'match_id': 4001,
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
    prob = clf.predict_presence_probability(
        synthetic_matches[0],
        all_wards=clf.api.extract_ward_data(synthetic_matches[0]),
        time_seconds=300,
        allied_team='radiant',
        objective_name='Roshan Pit & Twin Gate (North)'
    )
    assert isinstance(prob, float)
    assert 0.0 <= prob <= 1.0

    should, p = clf.should_deward(
        synthetic_matches[0],
        all_wards=clf.api.extract_ward_data(synthetic_matches[0]),
        time_seconds=300,
        allied_team='radiant',
        objective_name='Roshan Pit & Twin Gate (North)',
        threshold=0.5
    )
    assert isinstance(should, bool)
