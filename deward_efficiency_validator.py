"""
Deward Efficiency & Validation Engine:
Validates real-world prediction accuracy, measuring:
1. True Positive Rate (Successful Dewards)
2. False Positive Rate (Wasted Sentries when objective was empty)
3. Location Miss Rate (Ward was in objective, but cliff was missed)
4. Conditional Spatial Precision (Given ward presence, did sentry hit?)
5. Sentry Economy (Gold efficiency of recommendations)
"""

import os
import json
import numpy as np
from typing import Dict, List, Tuple

from opendota_api import OpenDotaAPI
from objective_ward_predictor import TacticalObjectivePredictor, TACTICAL_OBJECTIVES


SENTRY_RADIUS_WORLD = 1000.0
SENTRY_RADIUS_CELLS = SENTRY_RADIUS_WORLD / 128.0
SENTRY_GOLD_COST = 50
OBSERVER_KILL_BOUNTY = 130 # Average bounty in patch 7.42a


def evaluate_deward_validation(test_matches: List[Dict],
                               predictor: TacticalObjectivePredictor,
                               api: OpenDotaAPI,
                               sample_interval_seconds: int = 120) -> Dict:
    """
    Run full end-to-end deward validation across match replays.
    """
    top1_stats = {'hits': 0, 'empty_objective': 0, 'location_misses': 0}
    top3_stats = {'hits': 0, 'empty_objective': 0, 'location_misses': 0}
    total_evaluations = 0

    objective_breakdowns = {name: {'hits_top1': 0, 'hits_top3': 0, 'empty': 0, 'misses': 0, 'total': 0}
                            for name in TACTICAL_OBJECTIVES}

    for d in test_matches:
        wds = api.extract_ward_data(d)
        dur = d.get('duration', 2400)

        for t in range(120, dur - 60, sample_interval_seconds):
            for allied in ['radiant', 'dire']:
                enemy = 'dire' if allied == 'radiant' else 'radiant'

                obj_name = predictor.infer_active_objective(d, t, allied)
                top_spots = predictor.predict_objective_sentries(obj_name, top_k=3)
                if not top_spots:
                    continue

                total_evaluations += 1
                ox, oy, r = TACTICAL_OBJECTIVES[obj_name]

                # Active enemy wards in objective
                active_in_obj = [w for w in wds if w.get('team') == enemy and w.get('type') == 'observer'
                                 and np.hypot(w['x'] - ox, w['y'] - oy) <= r
                                 and w['time'] <= t < (w.get('left_time') or (w['time'] + w.get('lifespan', 360)))]

                has_ward = len(active_in_obj) > 0
                objective_breakdowns[obj_name]['total'] += 1

                # Top-1 Check
                s1 = top_spots[0]
                if not has_ward:
                    top1_stats['empty_objective'] += 1
                    top3_stats['empty_objective'] += 1
                    objective_breakdowns[obj_name]['empty'] += 1
                else:
                    hit1 = any(np.hypot(w['x'] - s1['cell_x'], w['y'] - s1['cell_y']) <= SENTRY_RADIUS_CELLS for w in active_in_obj)
                    hit3 = any(min(np.hypot(w['x'] - s['cell_x'], w['y'] - s['cell_y']) for s in top_spots[:3]) <= SENTRY_RADIUS_CELLS for w in active_in_obj)

                    if hit1:
                        top1_stats['hits'] += 1
                        objective_breakdowns[obj_name]['hits_top1'] += 1
                    else:
                        top1_stats['location_misses'] += 1

                    if hit3:
                        top3_stats['hits'] += 1
                        objective_breakdowns[obj_name]['hits_top3'] += 1
                    else:
                        top3_stats['location_misses'] += 1
                        objective_breakdowns[obj_name]['misses'] += 1

    n_with_ward = top1_stats['hits'] + top1_stats['location_misses']

    # Economic ROI calculation
    # Net Gold = (Successful Dewards * Bounty) - (Sentries Placed * Cost)
    net_gold_top1 = (top1_stats['hits'] * OBSERVER_KILL_BOUNTY) - (total_evaluations * SENTRY_GOLD_COST)
    net_gold_top3 = (top3_stats['hits'] * OBSERVER_KILL_BOUNTY) - (total_evaluations * 3 * SENTRY_GOLD_COST)

    return {
        'total_evaluations': total_evaluations,
        'moments_with_active_ward': n_with_ward,
        'top1': {
            'hits': top1_stats['hits'],
            'empty': top1_stats['empty_objective'],
            'location_misses': top1_stats['location_misses'],
            'overall_precision': float(top1_stats['hits'] / total_evaluations * 100) if total_evaluations > 0 else 0.0,
            'conditional_precision': float(top1_stats['hits'] / n_with_ward * 100) if n_with_ward > 0 else 0.0,
            'net_gold': net_gold_top1
        },
        'top3': {
            'hits': top3_stats['hits'],
            'empty': top3_stats['empty_objective'],
            'location_misses': top3_stats['location_misses'],
            'overall_precision': float(top3_stats['hits'] / total_evaluations * 100) if total_evaluations > 0 else 0.0,
            'conditional_precision': float(top3_stats['hits'] / n_with_ward * 100) if n_with_ward > 0 else 0.0,
            'net_gold': net_gold_top3
        },
        'objectives': objective_breakdowns
    }


def main():
    api = OpenDotaAPI()
    with open('data/tournament_matches.json') as f:
        matches_meta = json.load(f)

    full_matches = [api.get_match_data(m['match_id'], use_cache=True) for m in matches_meta]
    train_m = full_matches[:28]
    test_m = full_matches[28:]

    predictor = TacticalObjectivePredictor()
    predictor.fit(train_m)

    val_res = evaluate_deward_validation(test_m, predictor, api)

    print("========================================================================================")
    print("     END-TO-END PREDICTION VALIDATION REPORT (WORKS vs. NOT ANALYSIS)                   ")
    print("========================================================================================")
    print(f"Total Evaluated Moments in Held-Out Test Matches: {val_res['total_evaluations']}")
    print(f"Moments Where an Enemy Ward Was Actually Present:  {val_res['moments_with_active_ward']} ({val_res['moments_with_active_ward']/val_res['total_evaluations']*100:.1f}%)")
    print(f"Moments Where the Objective Was Completely Empty:  {val_res['top1']['empty']} ({val_res['top1']['empty']/val_res['total_evaluations']*100:.1f}%)\n")

    print("1. SINGLE SENTRY RECOMMENDATION (Top-1):")
    print(f"   ✓ Successful Dewards (HIT)            : {val_res['top1']['hits']:3d} ({val_res['top1']['overall_precision']:4.1f}% overall)")
    print(f"   ✗ Wasted Sentry (OBJECTIVE EMPTY)     : {val_res['top1']['empty']:3d} ({val_res['top1']['empty']/val_res['total_evaluations']*100:4.1f}%)")
    print(f"   ✗ Location Miss (WARD IN OBJ MISSED)  : {val_res['top1']['location_misses']:3d} ({val_res['top1']['location_misses']/val_res['total_evaluations']*100:4.1f}%)")
    print(f"   ★ Conditional Precision (Given Ward)  : {val_res['top1']['conditional_precision']:4.1f}%\n")

    print("2. THREE SENTRIES RECOMMENDATION SET (Top-3):")
    print(f"   ✓ Successful Dewards (HIT)            : {val_res['top3']['hits']:3d} ({val_res['top3']['overall_precision']:4.1f}% overall)")
    print(f"   ✗ Wasted Sentries (OBJECTIVE EMPTY)   : {val_res['top3']['empty']:3d} ({val_res['top3']['empty']/val_res['total_evaluations']*100:4.1f}%)")
    print(f"   ✗ Location Miss (WARD IN OBJ MISSED)  : {val_res['top3']['location_misses']:3d} ({val_res['top3']['location_misses']/val_res['total_evaluations']*100:4.1f}%)")
    print(f"   ★ Conditional Precision (Given Ward)  : {val_res['top3']['conditional_precision']:4.1f}%\n")

    print("========================================================================================")
    print("     OBJECTIVE-BY-OBJECTIVE CONDITIONAL HIT RATES (WHEN ENEMY WARD WAS PRESENT)         ")
    print("========================================================================================")
    print("Objective Name                      | Moments with Ward | Top-1 Sentry Hit | Top-3 Sentries Hit")
    print("-" * 88)
    for name, stats in val_res['objectives'].items():
        w_cnt = stats['hits_top1'] + stats['misses']
        if w_cnt > 0:
            h1 = stats['hits_top1'] / w_cnt * 100.0
            h3 = stats['hits_top3'] / w_cnt * 100.0
            print(f"{name:35s} |        {w_cnt:2d}         |      {h1:5.1f}%      |      {h3:5.1f}%")
    print("========================================================================================")


if __name__ == "__main__":
    main()
