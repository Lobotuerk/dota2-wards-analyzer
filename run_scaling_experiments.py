"""
Data scaling experiment runner for Dota 2 Ward Predictor:
Trains across 25%, 50%, 75%, and 100% of the training set across 3 distinct seeds.
Evaluates on the same held-out test set composed strictly of pro matches from
DreamLeague Season 30 and BLAST SLAM IX on Patch 7.42a.
"""

import os
import json
import argparse
from typing import Dict, List, Tuple
import numpy as np

from opendota_api import OpenDotaAPI
from ward_predictor_pipeline import WardPredictorPipeline
from evaluate_predictors import run_temporal_match_evaluation


def load_tournament_matches(json_index_path: str = "data/tournament_matches.json") -> List[Dict]:
    """
    Load cached match dictionaries for all tournament matches in the index.
    """
    api = OpenDotaAPI()
    with open(json_index_path, 'r', encoding='utf-8') as f:
        entries = json.load(f)

    full_matches = []
    print(f"Loading {len(entries)} matches from local cache...")
    for item in entries:
        mid = item['match_id']
        data = api.get_match_data(mid, use_cache=True)
        if data:
            full_matches.append(data)

    print(f"Successfully loaded {len(full_matches)} full match data objects.")
    return full_matches


def run_scaling_benchmark(matches: List[Dict], seeds: List[int] = [42, 123, 999],
                         fractions: List[float] = [0.25, 0.50, 0.75, 1.00],
                         epochs: int = 20) -> Dict:
    """
    Execute data scaling benchmark across seeds and data fractions.
    """
    results_by_fraction = {f: {'nn_hit1': [], 'nn_hit3': [], 'nn_hit5': [],
                              'kde_hit1': [], 'kde_hit3': [], 'kde_hit5': []}
                          for f in fractions}

    n_matches = len(matches)
    n_test = max(4, int(n_matches * 0.20))
    n_train = n_matches - n_test

    print(f"Total Matches: {n_matches} | Train: {n_train} | Held-out Test: {n_test}")

    for seed_idx, seed in enumerate(seeds, 1):
        print(f"\n{'='*70}")
        print(f"   SEED {seed} ({seed_idx}/{len(seeds)})")
        print(f"{'='*70}")

        rng = np.random.default_rng(seed)
        shuffled_indices = rng.permutation(n_matches)

        train_idx = shuffled_indices[:n_train]
        test_idx = shuffled_indices[n_train:]

        train_pool = [matches[i] for i in train_idx]
        test_set = [matches[i] for i in test_idx]

        for frac in fractions:
            subset_size = max(4, int(len(train_pool) * frac))
            current_train = train_pool[:subset_size]

            print(f"\n--- Seed {seed} | Data Fraction: {int(frac*100)}% ({len(current_train)} matches) ---")

            pipeline = WardPredictorPipeline(
                grid_size=64,
                n_states=6,
                in_channels=1,
                state_encoder_type="neural",
                use_team_profiles=True
            )
            pipeline.train(current_train, nn_epochs=epochs)

            # Evaluate on held-out test set
            test_metrics = []
            for test_m in test_set:
                wards = pipeline.api.extract_ward_data(test_m)
                m_res = run_temporal_match_evaluation(pipeline, test_m, wards, sample_interval_seconds=120)
                if m_res:
                    test_metrics.append(m_res)

            if test_metrics:
                nn_h1 = float(np.mean([m['nn_hit_1_pct'] for m in test_metrics]))
                nn_h3 = float(np.mean([m['nn_hit_3_pct'] for m in test_metrics]))
                nn_h5 = float(np.mean([m['nn_hit_5_pct'] for m in test_metrics]))

                kde_h1 = float(np.mean([m['kde_hit_1_pct'] for m in test_metrics]))
                kde_h3 = float(np.mean([m['kde_hit_3_pct'] for m in test_metrics]))
                kde_h5 = float(np.mean([m['kde_hit_5_pct'] for m in test_metrics]))

                results_by_fraction[frac]['nn_hit1'].append(nn_h1)
                results_by_fraction[frac]['nn_hit3'].append(nn_h3)
                results_by_fraction[frac]['nn_hit5'].append(nn_h5)

                results_by_fraction[frac]['kde_hit1'].append(kde_h1)
                results_by_fraction[frac]['kde_hit3'].append(kde_h3)
                results_by_fraction[frac]['kde_hit5'].append(kde_h5)

                print(f"  Result [Frac={int(frac*100)}%]: Path B Top-1={nn_h1:.1f}% | Top-3={nn_h3:.1f}% | Top-5={nn_h5:.1f}%")

    return results_by_fraction


def main():
    parser = argparse.ArgumentParser(description="Run Data Scaling Experiments")
    parser.add_argument("--epochs", type=int, default=18, help="Epochs per run")
    parser.add_argument("--output-file", type=str, default="results/scaling_experiment_report.txt")
    args = parser.parse_args()

    matches = load_tournament_matches("data/tournament_matches.json")
    fractions = [0.25, 0.50, 0.75, 1.00]
    seeds = [42, 123, 999]

    results = run_scaling_benchmark(matches, seeds=seeds, fractions=fractions, epochs=args.epochs)

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, 'w', encoding='utf-8') as f:
        f.write("====================================================================================\n")
        f.write("     DATA SCALING BENCHMARK ON PATCH 7.42a PRO MATCHES (DL S30 & BLAST SLAM IX)     \n")
        f.write("====================================================================================\n\n")
        f.write(f"Total Matches: {len(matches)} | Evaluated across Seeds: {seeds}\n")
        f.write("Averaged Metrics on Held-Out Test Pro Matches:\n\n")
        f.write("Train Frac | Train Matches | Path B Top-1 Hit | Path B Top-3 Hit | Path B Top-5 Hit | Path A (KDE) Top-1\n")
        f.write("-" * 92 + "\n")

        n_test = max(4, int(len(matches) * 0.20))
        n_train = len(matches) - n_test

        for frac in fractions:
            cnt = max(4, int(n_train * frac))
            b_h1 = np.mean(results[frac]['nn_hit1'])
            b_h3 = np.mean(results[frac]['nn_hit3'])
            b_h5 = np.mean(results[frac]['nn_hit5'])
            a_h1 = np.mean(results[frac]['kde_hit1'])

            f.write(f"   {int(frac*100):3d}%    |    {cnt:2d} matches  |      {b_h1:5.1f}%      |      {b_h3:5.1f}%      |      {b_h5:5.1f}%      |      {a_h1:5.1f}%\n")

        f.write("====================================================================================\n")

    print(f"\n✓ Scaling experiment complete! Saved report to {args.output_file}:")
    with open(args.output_file) as f:
        print(f.read())


if __name__ == "__main__":
    main()
