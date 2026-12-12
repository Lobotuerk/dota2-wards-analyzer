"""
Unit tests for the Unsupervised Objective Catalog Optimizer.
"""

import pytest
import numpy as np
from unsupervised_objective_catalog import UnsupervisedObjectiveCatalog


def test_unsupervised_objective_catalog_synthetic():
    catalog = UnsupervisedObjectiveCatalog(k_clusters=4)

    synthetic_matches = [
        {
            'match_id': 6001,
            'duration': 1800,
            'radiant_team_id': 101,
            'dire_team_id': 102,
            'players': [
                {
                    'player_slot': 0,
                    'isRadiant': True,
                    'obs_log': [
                        {'time': 100, 'x': 85.0, 'y': 175.0, 'ehandle': 1, 'lifespan': 360},
                        {'time': 200, 'x': 86.0, 'y': 174.0, 'ehandle': 2, 'lifespan': 360},
                        {'time': 300, 'x': 162.0, 'y': 140.0, 'ehandle': 3, 'lifespan': 360},
                        {'time': 400, 'x': 163.0, 'y': 139.0, 'ehandle': 4, 'lifespan': 360},
                        {'time': 500, 'x': 118.0, 'y': 138.0, 'ehandle': 5, 'lifespan': 360},
                        {'time': 600, 'x': 119.0, 'y': 137.0, 'ehandle': 6, 'lifespan': 360},
                        {'time': 700, 'x': 138.0, 'y': 118.0, 'ehandle': 7, 'lifespan': 360},
                        {'time': 800, 'x': 139.0, 'y': 117.0, 'ehandle': 8, 'lifespan': 360},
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
    assert len(catalog.objectives) <= 4
    for name, obj in catalog.objectives.items():
        assert 'center_cell' in obj
        assert 'center_world' in obj
        assert 'radius_world' in obj
        assert 'cliffs' in obj

    # Test optimize_k
    coords = np.random.uniform(54, 202, size=(50, 2)).astype(np.float32)
    res = catalog.optimize_k(coords, k_min=2, k_max=4)
    assert 'best_k' in res
    assert 2 <= res['best_k'] <= 4
