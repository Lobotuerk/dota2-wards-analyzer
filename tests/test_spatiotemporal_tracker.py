"""
Unit tests for Spatio-Temporal Tactical Belief State Machine.
"""

import pytest
import numpy as np
from spatiotemporal_vision_tracker import (
    SpatioTemporalVisionTracker,
    AnchorBeliefState,
    SENTRY_RADIUS_CELLS
)


def test_spatiotemporal_tracker_initialization():
    anchors = np.array([[100.0, 100.0], [150.0, 150.0], [80.0, 160.0]], dtype=np.float32)
    tracker = SpatioTemporalVisionTracker(anchors=anchors)
    assert tracker.num_anchors == 3
    assert len(tracker.current_states) == 3
    assert tracker.current_states[0] == AnchorBeliefState.STALE_FOG_DECAYING


def test_spatiotemporal_tracker_filter_ranking():
    anchors = np.array([[100.0, 100.0], [150.0, 150.0]], dtype=np.float32)
    tracker = SpatioTemporalVisionTracker(anchors=anchors)

    # Force anchor 0 into CERTIFIED_CLEAN and anchor 1 into HIGH_SUSPICION
    tracker.current_states[0] = AnchorBeliefState.CERTIFIED_CLEAN
    tracker.belief_multipliers[0] = 0.05

    tracker.current_states[1] = AnchorBeliefState.HIGH_SUSPICION_WARD_SEEDED
    tracker.belief_multipliers[1] = 3.5

    candidates = [
        {'cell_x': 100.0, 'cell_y': 100.0, 'confidence': 0.8},
        {'cell_x': 150.0, 'cell_y': 150.0, 'confidence': 0.3}
    ]

    ranked = tracker.filter_and_rank_candidates(candidates, top_k=2, diverse_nms=False)
    assert len(ranked) == 2
    # Anchor 1 should be ranked #1 because of the 3.5x multiplier (0.3 * 3.5 = 1.05 > 0.8 * 0.05 = 0.04)
    assert ranked[0]['cell_x'] == 150.0
    assert ranked[0]['belief_state'] == AnchorBeliefState.HIGH_SUSPICION_WARD_SEEDED.value
    assert ranked[1]['cell_x'] == 100.0
    assert ranked[1]['belief_state'] == AnchorBeliefState.CERTIFIED_CLEAN.value
