"""
Evaluation and benchmark script comparing Path A (KDE) vs Path B (Neural Network)
on real professional Dota 2 matches.
"""

import os
import glob
import json
import argparse
from typing import Dict, List, Tuple, Optional
import numpy as np

from ward_predictor_pipeline import WardPredictorPipeline
from opendota_api import OpenDotaAPI


def evaluate_model_on_wards(pipeline: WardPredictorPipeline,
                            test_match: Dict,
                            all_wards: List[Dict],
                            allied_team: str) -> Dict:
    """
    Evaluate Path A and Path B predictions on all enemy observer wards in a test match.
    """
    enemy_team = 'dire' if allied_team == 'radiant' else 'radiant'
    enemy_wards = [w for w in all_wards if w.get('team') == enemy_team and w.get('type') == 'observer']

    if not enemy_wards:
        return {}

    # Sentry Ward True Sight radius (1000 world units / 128.0 = 7.8125 cells)
    SENTRY_RADIUS_WORLD = 1000.0
    SENTRY_RADIUS_CELLS = SENTRY_RADIUS_WORLD / 128.0

    kde_distances = []
    nn_distances = []
    kde_top5_hits = []
    nn_top5_hits = []

    kde_sentry_hit_top1 = []
    kde_sentry_hit_top3 = []
    kde_sentry_hit_top5 = []

    nn_sentry_hit_top1 = []
    nn_sentry_hit_top3 = []
    nn_sentry_hit_top5 = []

    for w in enemy_wards:
        wx, wy = w.get('x'), w.get('y')
        if wx is None or wy is None:
            continue
        t = w.get('time', 0)

        # Run prediction right before or at ward placement
        pred = pipeline.predict(
            match_data=test_match,
            all_wards=all_wards,
            time_seconds=t,
            allied_team=allied_team
        )

        # 1. Distance & Sentry True Sight hits
        spots_kde = pred['path_a_kde']['top_spots']
        spots_nn = pred['path_b_nn']['top_spots']

        if spots_kde:
            dists_kde = [np.hypot(wx - s['cell_x'], wy - s['cell_y']) for s in spots_kde]
            min_dist_kde = min(dists_kde)
            kde_distances.append(min_dist_kde)

            # Hit if actual ward is within Sentry True Sight radius of predicted spots
            kde_sentry_hit_top1.append(dists_kde[0] <= SENTRY_RADIUS_CELLS)
            kde_sentry_hit_top3.append(any(d <= SENTRY_RADIUS_CELLS for d in dists_kde[:3]))
            kde_sentry_hit_top5.append(any(d <= SENTRY_RADIUS_CELLS for d in dists_kde[:5]))

        if spots_nn:
            dists_nn = [np.hypot(wx - s['cell_x'], wy - s['cell_y']) for s in spots_nn]
            min_dist_nn = min(dists_nn)
            nn_distances.append(min_dist_nn)

            nn_sentry_hit_top1.append(dists_nn[0] <= SENTRY_RADIUS_CELLS)
            nn_sentry_hit_top3.append(any(d <= SENTRY_RADIUS_CELLS for d in dists_nn[:3]))
            nn_sentry_hit_top5.append(any(d <= SENTRY_RADIUS_CELLS for d in dists_nn[:5]))

        # 2. Top 5% probability mass coverage
        density_kde = pred['path_a_kde']['density']
        density_nn = pred['path_b_nn']['density']

        gx, gy = pipeline.territory_model.cell_to_grid(wx, wy)
        threshold_kde = np.percentile(density_kde, 95)
        threshold_nn = np.percentile(density_nn, 95)

        kde_top5_hits.append(bool(density_kde[gy, gx] >= threshold_kde))
        nn_top5_hits.append(bool(density_nn[gy, gx] >= threshold_nn))

    return {
        'num_test_wards': len(enemy_wards),
        'kde_mean_dist_cells': float(np.mean(kde_distances)) if kde_distances else 0.0,
        'nn_mean_dist_cells': float(np.mean(nn_distances)) if nn_distances else 0.0,
        'kde_mean_dist_world': float(np.mean(kde_distances) * 128.0) if kde_distances else 0.0,
        'nn_mean_dist_world': float(np.mean(nn_distances) * 128.0) if nn_distances else 0.0,
        'kde_top5pct_hit_rate': float(np.mean(kde_top5_hits)) if kde_top5_hits else 0.0,
        'nn_top5pct_hit_rate': float(np.mean(nn_top5_hits)) if nn_top5_hits else 0.0,
        'kde_sentry_hit_top1': float(np.mean(kde_sentry_hit_top1)) if kde_sentry_hit_top1 else 0.0,
        'kde_sentry_hit_top3': float(np.mean(kde_sentry_hit_top3)) if kde_sentry_hit_top3 else 0.0,
        'kde_sentry_hit_top5': float(np.mean(kde_sentry_hit_top5)) if kde_sentry_hit_top5 else 0.0,
        'nn_sentry_hit_top1': float(np.mean(nn_sentry_hit_top1)) if nn_sentry_hit_top1 else 0.0,
        'nn_sentry_hit_top3': float(np.mean(nn_sentry_hit_top3)) if nn_sentry_hit_top3 else 0.0,
        'nn_sentry_hit_top5': float(np.mean(nn_sentry_hit_top5)) if nn_sentry_hit_top5 else 0.0
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Path A (KDE) vs Path B (Neural Network) Ward Predictors")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs for Neural U-Net")
    parser.add_argument("--output-dir", type=str, default="results/predictor_evaluation",
                        help="Output directory for benchmark reports and comparison images")
    args = parser.parse_args()

    # Load matches from .cache/matches
    match_files = glob.glob(".cache/matches/*.json")
    if not match_files:
        print("No cached matches found in .cache/matches/. Run main.py first to cache matches.")
        return

    print(f"Loading {len(match_files)} matches from cache...")
    matches = []
    for p in match_files:
        try:
            with open(p, 'r', encoding='utf-8') as f:
                d = json.load(f)
                if 'players' in d and any('obs_log' in pl for pl in d.get('players', [])):
                    matches.append(d)
        except Exception:
            pass

    print(f"Found {len(matches)} fully parsed matches with ward logs.")
    if len(matches) < 2:
        print("Need at least 2 parsed matches for train/test evaluation.")
        train_matches = matches
        test_matches = matches
    else:
        # Split train / test
        train_matches = matches[:-2]
        test_matches = matches[-2:]

    print(f"Train matches: {len(train_matches)}, Test matches: {len(test_matches)}")

    # Initialize and train pipeline
    pipeline = WardPredictorPipeline(grid_size=64, n_states=4)
    train_stats = pipeline.train(train_matches, nn_epochs=args.epochs)

    print("\n=== Unsupervised Game States Discovered ===")
    for sid, sname in train_stats['states_discovered'].items():
        print(f"  State {sid}: {sname}")

    # Evaluate on test matches
    os.makedirs(args.output_dir, exist_ok=True)
    all_metrics = []

    for idx, test_m in enumerate(test_matches, 1):
        mid = test_m.get('match_id')
        print(f"\nEvaluating on Test Match {mid} ({idx}/{len(test_matches)})...")
        wards = pipeline.api.extract_ward_data(test_m)

        # Test from Radiant perspective (predicting Dire wards)
        metrics_rad = evaluate_model_on_wards(pipeline, test_m, wards, allied_team='radiant')
        # Test from Dire perspective (predicting Radiant wards)
        metrics_dire = evaluate_model_on_wards(pipeline, test_m, wards, allied_team='dire')

        all_metrics.extend([metrics_rad, metrics_dire])

        # Generate visual comparison snapshot around mid-game (minute 15 = 900s)
        test_time = 900
        pred = pipeline.predict(test_m, wards, time_seconds=test_time, allied_team='radiant')
        actual_dire = [w for w in wards if w.get('team') == 'dire' and w.get('type') == 'observer' and abs(w.get('time', 0) - test_time) <= 300]

        img_path = os.path.join(args.output_dir, f"match_{mid}_prediction_comparison.png")
        pipeline.visualize_prediction_comparison(pred, actual_enemy_wards=actual_dire, save_path=img_path)

    # Aggregate Benchmark Report
    valid_metrics = [m for m in all_metrics if m]
    if valid_metrics:
        avg_kde_dist = np.mean([m['kde_mean_dist_world'] for m in valid_metrics])
        avg_nn_dist = np.mean([m['nn_mean_dist_world'] for m in valid_metrics])
        avg_kde_hit = np.mean([m['kde_top5pct_hit_rate'] for m in valid_metrics]) * 100
        avg_nn_hit = np.mean([m['nn_top5pct_hit_rate'] for m in valid_metrics]) * 100

        # Sentry True Sight Hit Rates
        kde_hit_1 = np.mean([m['kde_sentry_hit_top1'] for m in valid_metrics]) * 100
        kde_hit_3 = np.mean([m['kde_sentry_hit_top3'] for m in valid_metrics]) * 100
        kde_hit_5 = np.mean([m['kde_sentry_hit_top5'] for m in valid_metrics]) * 100

        nn_hit_1 = np.mean([m['nn_sentry_hit_top1'] for m in valid_metrics]) * 100
        nn_hit_3 = np.mean([m['nn_sentry_hit_top3'] for m in valid_metrics]) * 100
        nn_hit_5 = np.mean([m['nn_sentry_hit_top5'] for m in valid_metrics]) * 100

        report_path = os.path.join(args.output_dir, "benchmark_report.txt")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("========================================================================\n")
            f.write("           WARD PREDICTOR BENCHMARK: PATH A (KDE) vs PATH B (NEURAL)   \n")
            f.write("========================================================================\n\n")

            f.write("SYSTEM ARCHITECTURE:\n")
            f.write("  1. Territory Model: Opposite team area defined as negative (1.0 - allied_vision)\n")
            f.write("  2. Game State Classifier: Unsupervised K-Means/GMM clustering over telemetry\n")
            f.write("  3. Path A: Parameterized 2D KDE with Bayesian shrinkage and territory mask\n")
            f.write("  4. Path B: Deep Learning FiLM U-Net with team and state embeddings\n")
            f.write("  5. Evaluation Metric: 1,000 unit Sentry Ward True Sight radius coverage\n\n")

            f.write("DISCOVERED GAME STATES:\n")
            for sid, sname in train_stats['states_discovered'].items():
                f.write(f"  - State {sid}: {sname}\n")
            f.write("\n")

            f.write("BENCHMARK RESULTS ON HELD-OUT TEST WARDS:\n")
            f.write(f"  Metric                             | Path A (KDE)   | Path B (Neural U-Net)\n")
            f.write("  " + "-" * 67 + "\n")
            f.write(f"  Mean Distance to Nearest Spot      | {avg_kde_dist:6.1f} units  | {avg_nn_dist:6.1f} units\n")
            f.write(f"  Top 5% Probability Cell Hit Rate   | {avg_kde_hit:6.1f}%       | {avg_nn_hit:6.1f}%\n")
            f.write("  " + "-" * 67 + "\n")
            f.write(f"  SENTRY DEWARD HIT RATES (1,000 Radius):\n")
            f.write(f"  - Top-1 Sentry Placed (1 ward)     | {kde_hit_1:6.1f}%       | {nn_hit_1:6.1f}%\n")
            f.write(f"  - Top-3 Sentries Placed (3 wards)  | {kde_hit_3:6.1f}%       | {nn_hit_3:6.1f}%\n")
            f.write(f"  - Top-5 Sentries Placed (5 wards)  | {kde_hit_5:6.1f}%       | {nn_hit_5:6.1f}%\n")
            f.write("========================================================================\n")

        print(f"\n✓ Benchmark report saved to {report_path}!")
        with open(report_path) as f:
            print(f.read())


if __name__ == "__main__":
    main()
