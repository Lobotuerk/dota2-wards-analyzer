"""
Unit tests for PlayerWardProfiler and spatial ward clustering.
"""

import pytest
import numpy as np
from player_analyzer import PlayerWardProfiler


def test_extract_player_wards_and_situations():
    profiler = PlayerWardProfiler()

    mock_match = {
        'match_id': 999999,
        'duration': 2400,
        'radiant_win': True,
        # Radiant gold advantage minute by minute
        # Min 0..4 even, Min 5..15 Radiant ahead (+4000), Min 16..25 Radiant very ahead (+10000)
        'radiant_gold_adv': [0, 500, 1000, 1500, 2000, 4000, 4500, 5000, 6000, 7000, 8000, 9000, 10000],
        'players': [
            {
                'player_slot': 2,
                'isRadiant': True,
                'account_id': 12345,
                'hero_id': 87,
                'obs_log': [
                    # Laning stage (t=120s -> min 2 -> lead = 1000 -> even)
                    {'time': 120, 'x': 110.0, 'y': 170.0, 'z': 128, 'ehandle': 1},
                    # Mid game (t=600s -> min 10 -> lead = 8000 -> ahead)
                    {'time': 600, 'x': 111.0, 'y': 171.0, 'z': 128, 'ehandle': 2},
                    # Late game (t=1600s -> min 26 -> lead = 10000 -> ahead)
                    {'time': 1600, 'x': 160.0, 'y': 90.0, 'z': 128, 'ehandle': 3}
                ],
                'sen_log': [],
                'obs_left_log': [
                    {'time': 150, 'ehandle': 1, 'attackername': 'npc_dota_hero_pudge'}  # Dewarded in 30s
                ],
                'sen_left_log': []
            },
            {
                'player_slot': 128,
                'isRadiant': False,
                'account_id': 67890,
                'hero_id': 16,
                'obs_log': [
                    # Dire player in mid game (t=600s -> Dire lead = -8000 -> behind)
                    {'time': 600, 'x': 120.0, 'y': 120.0, 'z': 128, 'ehandle': 4}
                ],
                'sen_log': [],
                'obs_left_log': [],
                'sen_left_log': []
            }
        ]
    }

    rad_wards = profiler.extract_player_wards_from_match(account_id=12345, match_data=mock_match)
    assert len(rad_wards) == 3

    # Check stage and situation for Radiant player
    w1 = rad_wards[0]
    assert w1['stage'] == 'laning'
    assert w1['state'] == 'even'
    assert w1['dewarded'] is True
    assert w1['attacker'] == 'npc_dota_hero_pudge'

    w2 = rad_wards[1]
    assert w2['stage'] == 'laning'  # 600s is 10min, laning threshold
    assert w2['state'] == 'ahead'

    w3 = rad_wards[2]
    assert w3['stage'] == 'late_game'
    assert w3['state'] == 'ahead'

    # Check Dire player
    dire_wards = profiler.extract_player_wards_from_match(account_id=67890, match_data=mock_match)
    assert len(dire_wards) == 1
    assert dire_wards[0]['state'] == 'behind'  # Negative radiant advantage = behind for Dire


def test_cluster_ward_spots():
    profiler = PlayerWardProfiler()

    wards = [
        # Spot A: 3 wards near (110, 170)
        {'x': 110.0, 'y': 170.0, 'type': 'observer', 'time': 100, 'dewarded': False, 'lifespan': 360, 'stage': 'laning', 'state': 'even', 'team': 'radiant'},
        {'x': 110.8, 'y': 170.5, 'type': 'observer', 'time': 300, 'dewarded': True,  'lifespan': 60,  'stage': 'laning', 'state': 'ahead', 'team': 'radiant'},
        {'x': 111.2, 'y': 169.8, 'type': 'sentry',   'time': 500, 'dewarded': False, 'lifespan': 420, 'stage': 'laning', 'state': 'ahead', 'team': 'radiant'},

        # Spot B: 2 wards near (163, 89)
        {'x': 163.0, 'y': 89.0,  'type': 'observer', 'time': 1200, 'dewarded': False, 'lifespan': 360, 'stage': 'mid_game', 'state': 'ahead', 'team': 'radiant'},
        {'x': 163.5, 'y': 89.2,  'type': 'observer', 'time': 1400, 'dewarded': False, 'lifespan': 360, 'stage': 'mid_game', 'state': 'behind', 'team': 'radiant'},

        # Spot C: 1 isolated ward in river (128, 128)
        {'x': 128.0, 'y': 128.0, 'type': 'observer', 'time': 2000, 'dewarded': False, 'lifespan': 360, 'stage': 'late_game', 'state': 'even', 'team': 'radiant'},
    ]

    clusters = profiler.cluster_ward_spots(wards, distance_threshold=3.5)

    assert len(clusters) == 3

    # Most frequent cluster should be Spot A (3 wards)
    c1 = clusters[0]
    assert c1['total_count'] == 3
    assert pytest.approx(c1['centroid_x'], 0.5) == 110.66
    assert pytest.approx(c1['centroid_y'], 0.5) == 170.10
    assert c1['observer_count'] == 2
    assert c1['sentry_count'] == 1
    assert c1['dewarded_count'] == 1
    assert pytest.approx(c1['deward_rate'], 0.01) == 0.333
    assert c1['stages']['laning'] == 3

    # Second cluster should be Spot B (2 wards)
    c2 = clusters[1]
    assert c2['total_count'] == 2
    assert pytest.approx(c2['centroid_x'], 0.5) == 163.25
    assert c2['dewarded_count'] == 0


def test_player_dossier_and_plots(tmp_path):
    profiler = PlayerWardProfiler()

    wards = [
        {'x': 110.0, 'y': 170.0, 'type': 'observer', 'time': 100, 'dewarded': False, 'lifespan': 360, 'stage': 'laning', 'state': 'ahead', 'team': 'radiant'},
        {'x': 163.0, 'y': 89.0,  'type': 'observer', 'time': 1200, 'dewarded': True,  'lifespan': 45,  'stage': 'mid_game', 'state': 'behind', 'team': 'radiant'},
    ]
    clusters = profiler.cluster_ward_spots(wards)

    out_file = tmp_path / "player_12345_dossier.txt"
    profiler.save_player_dossier(12345, wards, clusters, str(out_file))
    assert out_file.exists()

    top_plot = tmp_path / "top_spots.png"
    profiler.plot_top_spots(wards, clusters, top_n=5, save_path=str(top_plot))
    assert top_plot.exists()

    sit_plot = tmp_path / "situations.png"
    profiler.plot_situational_comparison(wards, save_path=str(sit_plot))
    assert sit_plot.exists()
