"""
Experiment: Testing the impact of adding public match data to the training set.
Evaluates on a held-out test set composed strictly of pro tournament matches (Patch 7.42a).
"""

import os
import json
import time
from typing import List, Dict
import requests
import numpy as np

from opendota_api import OpenDotaAPI
from ward_predictor_pipeline import WardPredictorPipeline
from evaluate_predictors import run_temporal_match_evaluation


def fetch_parsed_pub_matches(api: OpenDotaAPI, target_count: int = 15) -> List[Dict]:
    """Fetch parsed high-MMR public match data from OpenDota."""
    print(f"Fetching {target_count} parsed public matches from OpenDota...")
    r = requests.get('https://api.opendota.com/api/parsedMatches', timeout=15)
    if r.status_code != 200:
        print(f"Failed to fetch parsedMatches: HTTP {r.status_code}")
        return []

    pub_ids = [item['match_id'] for item in r.json()][:target_count * 2]
    pub_matches = []

    for mid in pub_ids:
        data = api.get_match_data(mid, use_cache=True)
        if not data:
            continue
        has_obs = any('obs_log' in p and p['obs_log'] for p in data.get('players', []))
        if has_obs:
            pub_matches.append(data)
            print(f"  [{len(pub_matches)}/{target_count}] Cached public match {mid}")

        if len(pub_matches) >= target_count:
            break
        time.sleep(0.3)

    return pub_matches


def main():
    api = OpenDotaAPI()

    # Load pro tournament matches
    with open('data/tournament_matches.json') as f:
        pro_meta = json.load(f)

    pro_matches = [api.get_match_data(m['match_id'], use_cache=True) for m in pro_meta]
    pro_train = pro_matches[:20]
    pro_test = pro_matches[20:27]

    print(f"Pro Train Matches: {len(pro_train)} | Pro Held-out Test Matches: {len(pro_test)}")

    # Fetch 15 public matches
    pub_matches = fetch_parsed_pub_matches(api, target_count=15)

    # Configuration 1: Pro Data ONLY (20 pro matches)
    print("\n--- Training Model 1: Pro Data Only (20 matches) ---")
    pipe_pro = WardPredictorPipeline(grid_size=64, n_states=6, in_channels=1,
                                     state_encoder_type="neural", use_team_profiles=True)
    pipe_pro.train(pro_train, nn_epochs=18)

    metrics_pro = []
    for test_m in pro_test:
        wards = api.extract_ward_data(test_m)
        res = run_temporal_match_evaluation(pipe_pro, test_m, wards, sample_interval_seconds=120)
        if res:
            metrics_pro.append(res)

    h1_pro = np.mean([m['nn_hit_1_pct'] for m in metrics_pro])
    h3_pro = np.mean([m['nn_hit_3_pct'] for m in metrics_pro])
    h5_pro = np.mean([m['nn_hit_5_pct'] for m in metrics_pro])

    # Configuration 2: Pro Data + Pub Data (20 pro matches + 15 pub matches = 35 matches)
    print("\n--- Training Model 2: Pro Data + Public Data (35 matches) ---")
    combined_train = pro_train + pub_matches
    pipe_combined = WardPredictorPipeline(grid_size=64, n_states=6, in_channels=1,
                                          state_encoder_type="neural", use_team_profiles=True)
    pipe_combined.train(combined_train, nn_epochs=18)

    metrics_comb = []
    for test_m in pro_test:
        wards = api.extract_ward_data(test_m)
        res = run_temporal_match_evaluation(pipe_combined, test_m, wards, sample_interval_seconds=120)
        if res:
            metrics_comb.append(res)

    h1_comb = np.mean([m['nn_hit_1_pct'] for m in metrics_comb])
    h3_comb = np.mean([m['nn_hit_3_pct'] for m in metrics_comb])
    h5_comb = np.mean([m['nn_hit_5_pct'] for m in metrics_comb])

    print("\n" + "=" * 75)
    print("      PUBLIC DATA ABLATION BENCHMARK (Evaluated on Pro Test Matches)      ")
    print("=" * 75)
    print(f"Training Set Composition          | Top-1 Sentry Hit | Top-3 Sentries Hit | Top-5 Sentries Hit")
    print("-" * 75)
    print(f"Pro Matches Only (20 matches)     |     {h1_pro:5.1f}%       |       {h3_pro:5.1f}%        |       {h5_pro:5.1f}%")
    print(f"Pro + Pub Matches (35 matches)    |     {h1_comb:5.1f}%       |       {h3_comb:5.1f}%        |       {h5_comb:5.1f}%")
    print("=" * 75)

    diff1 = h1_comb - h1_pro
    diff3 = h3_comb - h3_pro
    if diff1 > 0:
        print(f"Conclusion: Adding public match data IMPROVED Top-1 accuracy by +{diff1:.1f}%!")
    else:
        print(f"Conclusion: Adding public match data DEGRADED Top-1 accuracy by {diff1:.1f}% (domain shift / noise)!")


if __name__ == "__main__":
    main()
