"""
ArgenDota (League 20057) - Team 10323121 ("mother of alto guiso") Experiment.
Tests whether a single match (the oldest game: 9079354255) generates an accurate
and predictive 8D team style embedding that holds true across all subsequent tournament matches.
"""

import json
import os
import numpy as np

from opendota_api import OpenDotaAPI
from team_profiler import TeamStyleProfiler
from ward_predictor_pipeline import WardPredictorPipeline
from evaluate_predictors import run_temporal_match_evaluation


TEAM_ID = 10323121
TEAM_NAME = "mother of alto guiso"
LEAGUE_ID = 20057

# Ordered chronologically by start_time:
MATCH_IDS = [
    9079354255, # Game 1 (Oldest, 2026-11-07 01:04 UTC)
    9079406822, # Game 2 (2026-11-07 02:30 UTC)
    9101956469, # Game 3 (2026-11-23 00:15 UTC)
    9108348992, # Game 4 (2026-11-28 01:11 UTC)
    9108392253, # Game 5 (2026-11-28 02:24 UTC)
    9111357304, # Game 6 (2026-11-29 23:16 UTC)
    9111384237, # Game 7 (2026-11-30 00:03 UTC)
    9112641676, # Game 8 (2026-12-01 00:26 UTC)
    9112673680  # Game 9 (2026-12-01 01:28 UTC)
]


def load_and_cache_matches(api: OpenDotaAPI) -> list:
    matches = []
    print(f"Loading {len(MATCH_IDS)} matches for team {TEAM_ID} in league {LEAGUE_ID}...")
    for mid in MATCH_IDS:
        data = api.get_match_data(mid, use_cache=True)
        if data and any('obs_log' in p and p['obs_log'] for p in data.get('players', [])):
            matches.append(data)
    print(f"Loaded {len(matches)} verified parsed matches.")
    return matches


def run_embedding_analysis(matches: list, api: OpenDotaAPI):
    profiler = TeamStyleProfiler(n_archetypes=4)
    feature_names = [
        "0: avg_ward_depth      (base distance)",
        "1: sentry_to_obs_ratio (vision budget)",
        "2: avg_ward_lifespan   (ward survival)",
        "3: deward_rate         (% wards found)",
        "4: spatial_spread      (map dispersion)",
        "5: river_cross_ratio   (enemy side %)",
        "6: early_ward_ratio    (first 10 min %)",
        "7: tempo_kill_pace     (combat tempo)"
    ]

    oldest_match = matches[0]
    rest_matches = matches[1:]

    print(f"\n--- Extracting 8D Style Embedding from Oldest Match ({oldest_match['match_id']}) ---")
    v_oldest = profiler.extract_team_features_from_matches(str(TEAM_ID), [oldest_match], api)

    print(f"\n--- Extracting 8D Style Embedding from ALL Remaining Matches ({len(rest_matches)} matches) ---")
    v_rest = profiler.extract_team_features_from_matches(str(TEAM_ID), rest_matches, api)

    print("\n" + "=" * 80)
    print("      8D TEAM STYLE VECTOR: OLDEST GAME vs. ALL SUBSEQUENT TOURNAMENT GAMES     ")
    print("=" * 80)
    print("Feature Name                                | Oldest Game | Subsequent Games | Diff")
    print("-" * 80)
    for i in range(8):
        v1 = v_oldest[i]
        v2 = v_rest[i]
        diff = abs(v1 - v2)
        print(f"{feature_names[i]:43s} |    {v1:5.3f}    |      {v2:5.3f}       | {diff:5.3f}")

    cos_sim_overall = float(np.dot(v_oldest, v_rest) / (np.linalg.norm(v_oldest) * np.linalg.norm(v_rest)))
    print("=" * 80)
    print(f"OVERALL COSINE SIMILARITY (Oldest Match vs. All Subsequent Matches): {cos_sim_overall*100:.2f}%\n")

    print("--- Per-Game Similarity (Oldest Game vs. Each Subsequent Game) ---")
    game_sims = []
    for idx, m in enumerate(rest_matches, 2):
        v_game = profiler.extract_team_features_from_matches(str(TEAM_ID), [m], api)
        sim = float(np.dot(v_oldest, v_game) / (np.linalg.norm(v_oldest) * np.linalg.norm(v_game)))
        game_sims.append(sim)
        print(f"  Game {idx} ({m['match_id']}, dur={m.get('duration')}s): Cosine Similarity = {sim*100:.1f}%")

    print(f"\nAverage Per-Game Cosine Similarity: {np.mean(game_sims)*100:.1f}% (Min: {np.min(game_sims)*100:.1f}%, Max: {np.max(game_sims)*100:.1f}%)")

    return v_oldest, v_rest


def main():
    api = OpenDotaAPI()
    matches = load_and_cache_matches(api)
    run_embedding_analysis(matches, api)


if __name__ == "__main__":
    main()
