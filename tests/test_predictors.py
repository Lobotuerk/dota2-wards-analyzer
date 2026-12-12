"""
Unit tests for the territory model, unsupervised game state classifier, and dual ward predictors.
"""

import pytest
import numpy as np
import torch

from territory_vision import DotaTerritoryModel
from game_state_classifier import UnsupervisedGameStateClassifier
from ward_predictor_kde import WardPredictorKDE
from ward_predictor_nn import WardPredictorNN, WardPredictionUNet
from ward_predictor_pipeline import WardPredictorPipeline


def test_territory_model_negative_area():
    tm = DotaTerritoryModel(grid_size=64)

    # Test Radiant base buildings
    alive_buildings = {
        'fountain': (69.8, 74.1),
        'npc_dota_goodguys_tower1_mid': (115.7, 117.0)
    }
    allied_vision = tm.compute_allied_vision(alive_buildings, active_wards=[])
    enemy_negative = 1.0 - allied_vision

    # Near Radiant fountain (cell 70, 74), allied vision should be near 1.0, enemy territory near 0.0
    gx_f, gy_f = tm.cell_to_grid(69.8, 74.1)
    assert allied_vision[gy_f, gx_f] > 0.90
    assert enemy_negative[gy_f, gx_f] < 0.10

    # In Dire base (cell 185, 180), allied vision should be 0.0, enemy territory should be 1.0
    gx_d, gy_d = tm.cell_to_grid(185.0, 180.0)
    assert allied_vision[gy_d, gx_d] < 0.05
    assert enemy_negative[gy_d, gx_d] > 0.95

    # Check complement equality
    assert np.allclose(allied_vision + enemy_negative, 1.0, atol=1e-5)


def test_unsupervised_state_classifier():
    clf = UnsupervisedGameStateClassifier(n_clusters=4)

    # Synthetic samples representing early, mid, ahead, behind
    samples = np.array([
        [0.05,  0.0, 1.0, 1.0,  0.0, 0.50, 0.2],  # Laning
        [0.10,  0.1, 1.0, 1.0,  0.0, 0.50, 0.4],  # Laning
        [0.35,  0.0, 0.8, 0.8,  0.0, 0.50, 0.6],  # Farming
        [0.55,  1.2, 0.9, 0.3,  0.6, 0.75, 0.8],  # Ahead
        [0.55, -1.2, 0.3, 0.9, -0.6, 0.25, 0.2],  # Behind
    ], dtype=np.float32)

    clf.fit(samples)
    assert clf.centroids is not None
    assert len(clf.centroids) == 4

    # Test prediction
    state_id, state_label = clf.predict(samples[0])
    assert 0 <= state_id < 4
    assert isinstance(state_label, str)


def test_extract_features_from_live_gsi():
    mock_gsi_payload = {
        'map': {
            'clock_time': 1200,
            'radiant_score': 18,
            'dire_score': 10,
            'daytime': False
        },
        'player': {
            'team_name': 'radiant'
        },
        'buildings': {
            'radiant': {
                'dota_goodguys_tower1_top': {'health': 1800},
                'dota_goodguys_tower1_mid': {'health': 1800},
                'dota_goodguys_tower1_bot': {'health': 0},
                'dota_goodguys_tower2_top': {'health': 2000},
                'dota_goodguys_tower2_mid': {'health': 2000},
                'dota_goodguys_tower2_bot': {'health': 2000},
                'dota_goodguys_tower3_top': {'health': 2000},
                'dota_goodguys_tower3_mid': {'health': 2000},
                'dota_goodguys_tower3_bot': {'health': 2000},
                'dota_goodguys_tower4_top': {'health': 2100},
                'dota_goodguys_tower4_bot': {'health': 2100}
            },
            'dire': {
                'dota_badguys_tower1_top': {'health': 0},
                'dota_badguys_tower1_mid': {'health': 0},
                'dota_badguys_tower1_bot': {'health': 0},
                'dota_badguys_tower2_top': {'health': 0},
                'dota_badguys_tower2_mid': {'health': 2000},
                'dota_badguys_tower2_bot': {'health': 2000},
                'dota_badguys_tower3_top': {'health': 2000},
                'dota_badguys_tower3_mid': {'health': 2000},
                'dota_badguys_tower3_bot': {'health': 2000},
                'dota_badguys_tower4_top': {'health': 2100},
                'dota_badguys_tower4_bot': {'health': 2100}
            }
        },
        'minimap': {
            'e_1': {'unitname': 'npc_dota_observer_wards', 'team': 2, 'xpos': 1100, 'ypos': -200}
        }
    }

    feat = UnsupervisedGameStateClassifier.extract_features_from_gsi(
        mock_gsi_payload,
        allied_territory_pct=0.68,
        active_allied_wards=1
    )

    assert feat.shape == (7,)
    # Time: 1200 / 3600 = 0.333
    assert pytest.approx(feat[0], 0.01) == 0.333
    # Kill diff: (18 - 10) / 15.0 = 8 / 15 = 0.533
    assert pytest.approx(feat[1], 0.01) == 0.533
    # Radiant alive towers: 10 / 11 = 0.909
    assert pytest.approx(feat[2], 0.01) == 0.909
    # Dire alive towers: 7 / 11 = 0.636
    assert pytest.approx(feat[3], 0.01) == 0.636
    # Tower diff: (10 - 7) / 11 = 3 / 11 = 0.273
    assert pytest.approx(feat[4], 0.01) == 0.273
    # Territory: 0.68
    assert pytest.approx(feat[5], 0.01) == 0.68
    # Active wards: 1 / 5 = 0.2
    assert pytest.approx(feat[6], 0.01) == 0.2


def test_ward_predictor_kde():
    predictor = WardPredictorKDE(grid_size=64)

    # Add observations
    predictor.add_ward_observation(team_id="101", state_id=2, x=110.0, y=170.0)
    predictor.add_ward_observation(team_id="101", state_id=2, x=111.0, y=171.0)
    predictor.add_ward_observation(team_id="102", state_id=2, x=160.0, y=90.0)

    # Predict density
    neg_terr = np.ones((64, 64), dtype=np.float32)
    density = predictor.predict_density(enemy_team_id="101", state_id=2, enemy_negative_territory=neg_terr)

    assert density.shape == (64, 64)
    assert pytest.approx(np.sum(density), 0.001) == 1.0

    # Hotspots
    spots = predictor.find_top_spots(density, top_k=3)
    assert len(spots) > 0
    # Top spot should be near (110.5, 170.5)
    top = spots[0]
    assert abs(top['cell_x'] - 110.5) < 5.0
    assert abs(top['cell_y'] - 170.5) < 5.0


def test_ward_predictor_nn_training_and_inference():
    predictor = WardPredictorNN(grid_size=64, device="cpu")

    # Generate synthetic training samples
    samples = []
    for i in range(12):
        s_map = np.random.rand(2, 64, 64).astype(np.float32)
        metrics = np.random.rand(7).astype(np.float32)
        samples.append({
            'spatial_map': s_map,
            'team_id': f"Team_{i % 3}",
            'state_id': i % 4,
            'metrics': metrics,
            'target_x': 110.0 + (i % 2) * 5.0,
            'target_y': 170.0 + (i % 2) * 5.0
        })

    loss = predictor.train_model(samples, epochs=3, lr=1e-3)
    assert isinstance(loss, float)
    assert loss > 0.0

    # Test inference
    test_map = np.ones((2, 64, 64), dtype=np.float32)
    test_metrics = np.zeros(7, dtype=np.float32)
    density = predictor.predict_density(test_map, enemy_team_id="Team_0", state_id=1, metrics=test_metrics)

    assert density.shape == (64, 64)
    assert pytest.approx(np.sum(density), 0.01) == 1.0

    spots = predictor.find_top_spots(density, top_k=5)
    assert len(spots) == 5


def test_neural_game_state_encoder(tmp_path):
    from neural_state_encoder import NeuralGameStateEncoder

    encoder = NeuralGameStateEncoder(n_clusters=6, latent_dim=16, device="cpu")

    # Generate synthetic telemetry vectors
    synthetic_telemetry = np.random.rand(24, 7).astype(np.float32)

    loss = encoder.train_encoder(synthetic_telemetry, epochs=5, lr=2e-3)
    assert isinstance(loss, float)
    assert encoder.is_trained is True

    # Test encoding single vector
    test_vec = synthetic_telemetry[0]
    sid, slabel, z_latent = encoder.encode(test_vec)

    assert 0 <= sid < 6
    assert isinstance(slabel, str)
    assert z_latent.shape == (16,)

    # Test save and load
    save_file = tmp_path / "test_encoder.pt"
    encoder.save(str(save_file))
    assert save_file.exists()

    loaded_enc = NeuralGameStateEncoder(n_clusters=6, latent_dim=16, device="cpu")
    loaded_enc.load(str(save_file))
    assert loaded_enc.is_trained is True

    sid2, _, _ = loaded_enc.encode(test_vec)
    assert sid2 == sid


def test_team_style_profiler():
    from team_profiler import TeamStyleProfiler

    profiler = TeamStyleProfiler(n_archetypes=4)

    # Test unseen team fallback
    default_prof = profiler.get_team_profile("Unseen_Team_999")
    assert default_prof.shape == (8,)
    assert np.all(default_prof >= 0.0) and np.all(default_prof <= 1.0)

    # Test archetype classification
    arch_id, arch_label = profiler.get_team_archetype("Unseen_Team_999")
    assert 0 <= arch_id < 4
    assert isinstance(arch_label, str)
