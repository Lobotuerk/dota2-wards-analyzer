"""
Unit tests for DotaMapVisualizer.
"""

import pytest
import numpy as np
from map_visualizer import DotaMapVisualizer


def test_normalize_coordinates_legacy():
    visualizer = DotaMapVisualizer(map_image_path=None, bound_mode="legacy")

    # Bottom-left (Radiant fountain area)
    nx, ny = visualizer.normalize_coordinates(64.0, 64.0)
    assert pytest.approx(nx, 0.001) == 0.0
    assert pytest.approx(ny, 0.001) == 0.0

    # Center (River)
    nx, ny = visualizer.normalize_coordinates(128.0, 128.0)
    assert pytest.approx(nx, 0.001) == 0.5
    assert pytest.approx(ny, 0.001) == 0.5

    # Top-right (Dire fountain area)
    nx, ny = visualizer.normalize_coordinates(192.0, 192.0)
    assert pytest.approx(nx, 0.001) == 1.0
    assert pytest.approx(ny, 0.001) == 1.0


def test_normalize_coordinates_expanded():
    visualizer = DotaMapVisualizer(map_image_path=None, bound_mode="expanded")

    # Bounds for Patch 7.33+ / 7.42: cell [54.0, 202.0]
    nx, ny = visualizer.normalize_coordinates(54.0, 54.0)
    assert pytest.approx(nx, 0.001) == 0.0
    assert pytest.approx(ny, 0.001) == 0.0

    nx, ny = visualizer.normalize_coordinates(128.0, 128.0)
    assert pytest.approx(nx, 0.001) == 0.5
    assert pytest.approx(ny, 0.001) == 0.5

    nx, ny = visualizer.normalize_coordinates(202.0, 202.0)
    assert pytest.approx(nx, 0.001) == 1.0
    assert pytest.approx(ny, 0.001) == 1.0

    # World units [-9472, +9472]
    nx, ny = visualizer.normalize_coordinates(-9472.0, -9472.0)
    assert pytest.approx(nx, 0.001) == 0.0
    assert pytest.approx(ny, 0.001) == 0.0

    nx, ny = visualizer.normalize_coordinates(0.0, 0.0, coord_system="world")
    assert pytest.approx(nx, 0.001) == 0.5
    assert pytest.approx(ny, 0.001) == 0.5


def test_normalize_hammer_units_conversion():
    visualizer = DotaMapVisualizer(map_image_path=None, bound_mode="legacy")

    # (0, 0) in Hammer world units with coord_system='world' -> cell (128, 128) -> norm (0.5, 0.5)
    nx, ny = visualizer.normalize_coordinates(0.0, 0.0, coord_system="world")
    assert pytest.approx(nx, 0.01) == 0.5
    assert pytest.approx(ny, 0.01) == 0.5

    # Negative coordinates auto-detected as world units
    nx, ny = visualizer.normalize_coordinates(-8192.0, -8192.0)
    assert pytest.approx(nx, 0.01) == 0.0
    assert pytest.approx(ny, 0.01) == 0.0


def test_analyze_ward_patterns():
    visualizer = DotaMapVisualizer(map_image_path=None)

    ward_events = [
        {'type': 'observer', 'team': 'radiant', 'time': 120, 'x': 100, 'y': 100, 'lifespan': 360, 'dewarded': False},
        {'type': 'observer', 'team': 'radiant', 'time': 450, 'x': 110, 'y': 150, 'lifespan': 50, 'dewarded': True},
        {'type': 'sentry', 'team': 'dire', 'time': 800, 'x': 140, 'y': 140, 'lifespan': 420, 'dewarded': False},
        {'type': 'observer', 'team': 'dire', 'time': 1600, 'x': 160, 'y': 170, 'lifespan': 360, 'dewarded': False},
    ]

    analysis = visualizer.analyze_ward_patterns(ward_events)

    assert analysis['total_wards'] == 4
    assert analysis['by_type']['observer'] == 3
    assert analysis['by_type']['sentry'] == 1
    assert analysis['by_team']['radiant'] == 2
    assert analysis['by_team']['dire'] == 2

    assert analysis['by_stage']['laning'] == 2
    assert analysis['by_stage']['mid_game'] == 1
    assert analysis['by_stage']['late_game'] == 1

    assert analysis['dewarded_count'] == 1
    assert analysis['deward_rate'] == 0.25
    assert analysis['avg_obs_lifespan'] == round((360 + 50 + 360) / 3, 1)


def test_plotting_and_heatmap_generation(tmp_path):
    visualizer = DotaMapVisualizer(map_image_path="map.png")

    ward_events = [
        {'type': 'observer', 'team': 'radiant', 'time': 120, 'x': 110.0, 'y': 171.9, 'dewarded': False},
        {'type': 'sentry', 'team': 'dire', 'time': 450, 'x': 146.4, 'y': 98.1, 'dewarded': True},
    ]

    plot_file = tmp_path / "test_wards.png"
    fig = visualizer.plot_wards(ward_events, title="Test Plot", save_path=str(plot_file))
    assert plot_file.exists()
    assert fig is not None

    heatmap_file = tmp_path / "test_heatmap.png"
    hm_fig = visualizer.create_heatmap(ward_events, title="Test Heatmap", save_path=str(heatmap_file))
    assert heatmap_file.exists()
    assert hm_fig is not None

    starting_file = tmp_path / "test_starting_wards.png"
    start_fig = visualizer.plot_starting_wards(ward_events, save_path=str(starting_file))
    assert starting_file.exists()
    assert start_fig is not None
