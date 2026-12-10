"""
Main application for fetching, analyzing, and visualizing Dota 2 ward placement data.
Supports single match analysis, batch processing of match ID lists, and game stage breakdowns.
"""

import os
import sys
import argparse
import time
from typing import List, Dict, Optional
from opendota_api import OpenDotaAPI
from map_visualizer import DotaMapVisualizer


def get_team_display_name(match_data: Dict, team: str) -> str:
    """
    Get display name for a team from match data.
    """
    if team == 'radiant':
        team_name = match_data.get('radiant_team_name')
        team_tag = match_data.get('radiant_team_tag')
    else:
        team_name = match_data.get('dire_team_name')
        team_tag = match_data.get('dire_team_tag')

    if team_name and team_tag:
        return f"{team_tag} ({team_name})"
    elif team_name:
        return team_name
    elif team_tag:
        return team_tag
    else:
        return team.title()


def load_match_ids(filename: Optional[str] = None) -> List[int]:
    """
    Load match IDs from specified file or default files (match_ids.txt, ids.txt).
    """
    filenames = [filename] if filename else ['match_ids.txt', 'ids.txt']
    match_ids: List[int] = []

    for fn in filenames:
        if not fn or not os.path.isfile(fn):
            continue
        try:
            with open(fn, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line and line.isdigit():
                        match_ids.append(int(line))
            if match_ids:
                print(f"Loaded {len(match_ids)} match IDs from {fn}")
                return match_ids
        except Exception as e:
            print(f"Error reading {fn}: {e}")

    return match_ids


def analyze_and_visualize_match(api: OpenDotaAPI,
                                visualizer: DotaMapVisualizer,
                                match_id: int,
                                base_output_dir: str = "results") -> bool:
    """
    Fetch, analyze, and generate visualizations for a single Dota 2 match.
    Results are saved into {base_output_dir}/match_{match_id}/.

    Args:
        api: OpenDotaAPI client instance.
        visualizer: DotaMapVisualizer instance.
        match_id: Match ID to process.
        base_output_dir: Base directory for results (default: "results").

    Returns:
        True if successfully analyzed, False otherwise.
    """
    try:
        match_data = api.get_match_data(match_id)
        if not match_data:
            print(f"  ✗ Failed to fetch match data for {match_id}")
            return False

        duration_minutes = match_data.get('duration', 0) // 60
        radiant_win = match_data.get('radiant_win', False)
        winner = "Radiant" if radiant_win else "Dire"
        print(f"  ✓ Match {match_id}: {duration_minutes}m duration, {winner} Victory")

        # Extract authentic ward data directly from player logs
        all_wards = api.extract_ward_data(match_data)

        if not all_wards:
            # Check if match was parsed
            is_parsed = 'radiant_gold_adv' in match_data or any('obs_log' in p for p in match_data.get('players', []))
            if not is_parsed:
                print(f"  ✗ Match {match_id} replay has not been parsed by OpenDota yet.")
                print("    Requesting parse from OpenDota...")
                api.request_parse(match_id)
                print("    Parse requested. Re-run after OpenDota finishes processing the replay.")
            else:
                print(f"  ✗ No ward placement data found in parsed replay for match {match_id}")
            return False

        print(f"  ✓ Extracted {len(all_wards)} authentic ward placements")

        r_name = get_team_display_name(match_data, 'radiant')
        d_name = get_team_display_name(match_data, 'dire')
        title = f"Ward Placements - {r_name} vs {d_name} (Match {match_id})"

        match_dir = os.path.join(base_output_dir, f"match_{match_id}")
        os.makedirs(match_dir, exist_ok=True)

        # 1. Full match ward scatter plot (distinguishing observers, sentries, and dewarded spots)
        visualizer.plot_wards(
            all_wards,
            title=title,
            save_path=os.path.join(match_dir, "wards.png"),
            show_dewards=True,
            show_plot=False
        )

        # 2. Starting Observer Wards (first 2 obs placed per team, typically before min 1)
        visualizer.plot_starting_wards(
            all_wards,
            match_data=match_data,
            save_path=os.path.join(match_dir, "wards_starting.png"),
            max_per_team=2
        )

        # 3. Density Heatmap overlaid on map
        visualizer.create_heatmap(
            all_wards,
            title=f"Ward Density Heatmap - Match {match_id}",
            save_path=os.path.join(match_dir, "heatmap.png"),
            show_map=True
        )

        # 4. Game Stage Breakdowns: Laning (0-10m), Mid Game (10-25m), Late Game (25m+)
        visualizer.plot_wards_by_stage(
            all_wards,
            match_data=match_data,
            save_prefix=os.path.join(match_dir, "wards")
        )

        # 5. Legacy pre-6min and post-6min plots
        visualizer.plot_wards_by_time(
            all_wards,
            match_data=match_data,
            time_threshold=360,
            save_prefix=os.path.join(match_dir, "wards")
        )

        # 6. Statistical Analysis Report
        analysis = visualizer.analyze_ward_patterns(all_wards)
        save_analysis_to_file(match_id, match_data, analysis, all_wards, output_dir=match_dir, api=api)

        print(f"  ✓ Saved outputs to {match_dir}/:")
        print(f"    - wards.png (Full match overlay)")
        print(f"    - wards_starting.png (First 2 starting observer wards per team)")
        print(f"    - heatmap.png (Density heatmap)")
        print(f"    - wards_laning.png, wards_mid_game.png, wards_late_game.png (Phase breakdowns)")
        print(f"    - analysis.txt (Detailed report)")

        return True

    except Exception as e:
        print(f"  ✗ Error analyzing match {match_id}: {e}")
        return False


def save_analysis_to_file(match_id: int, match_data: Dict, analysis: Dict,
                          ward_events: List[Dict], output_dir: str,
                          api: Optional[OpenDotaAPI] = None):
    """
    Save detailed ward analysis and statistics to a text report in output_dir/analysis.txt.
    """
    filepath = os.path.join(output_dir, "analysis.txt")
    duration_minutes = match_data.get('duration', 0) // 60
    radiant_win = match_data.get('radiant_win', False)

    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"=== Ward Analysis for Match {match_id} ===\n\n")
            f.write(f"Match Duration: {duration_minutes} minutes\n")
            f.write(f"Winner: {'Radiant' if radiant_win else 'Dire'}\n")
            f.write(f"Game Mode: {match_data.get('game_mode', 'Unknown')}\n\n")

            f.write(f"Total Wards Placed: {analysis['total_wards']}\n")
            f.write(f"Observer Wards: {analysis['by_type'].get('observer', 0)}\n")
            f.write(f"Sentry Wards: {analysis['by_type'].get('sentry', 0)}\n")
            f.write(f"Dewarded Wards (Early Kills): {analysis.get('dewarded_count', 0)} ({analysis.get('deward_rate', 0)*100:.1f}%)\n")
            if analysis.get('avg_obs_lifespan'):
                f.write(f"Average Observer Lifespan: {analysis['avg_obs_lifespan']}s / 360s\n")
            f.write("\n")

            f.write("By Team:\n")
            for team, count in analysis['by_team'].items():
                f.write(f"  {team.title()}: {count}\n")
            f.write("\n")

            f.write("By Game Stage:\n")
            f.write(f"  Laning Phase (0-10 min): {analysis['by_stage'].get('laning', 0)} wards\n")
            f.write(f"  Mid Game (10-25 min): {analysis['by_stage'].get('mid_game', 0)} wards\n")
            f.write(f"  Late Game (25+ min): {analysis['by_stage'].get('late_game', 0)} wards\n\n")

            if 'players' in match_data:
                f.write("Player Ward Statistics:\n")
                f.write("Slot | Team    | Hero                 | Obs Placed | Sen Placed | Obs Kills | Sen Kills\n")
                f.write("-" * 81 + "\n")

                for p in match_data['players']:
                    slot = p.get('player_slot', 0)
                    is_rad = (slot & 128) == 0
                    team = "Radiant" if is_rad else "Dire   "
                    hero_id = p.get('hero_id', 0)
                    hero_name = api.get_hero_name(hero_id) if api else f"Hero {hero_id}"
                    obs_p = p.get('obs_placed', 0)
                    sen_p = p.get('sen_placed', 0)
                    obs_k = p.get('observer_kills', 0)
                    sen_k = p.get('sentry_kills', 0)

                    f.write(f" {slot:3d} | {team} | {hero_name:20s} |     {obs_p:2d}     |     {sen_p:2d}     |    {obs_k:2d}     |    {sen_k:2d}\n")

    except Exception as e:
        print(f"Warning: Failed to save analysis report {filepath}: {e}")


def batch_process(match_ids: List[int], api: OpenDotaAPI, visualizer: DotaMapVisualizer,
                  base_output_dir: str = "results"):
    """
    Process a list of match IDs sequentially.
    """
    print(f"\nProcessing {len(match_ids)} match IDs into {base_output_dir}/...")
    successful = 0

    for i, match_id in enumerate(match_ids, 1):
        print(f"\n[{i}/{len(match_ids)}] Processing match {match_id}...")
        success = analyze_and_visualize_match(api, visualizer, match_id, base_output_dir=base_output_dir)
        if success:
            successful += 1
        if i < len(match_ids):
            time.sleep(1)

    print(f"\n=== Summary ===")
    print(f"Total Matches: {len(match_ids)}")
    print(f"Successfully Analyzed: {successful}")
    print(f"Results stored under: {base_output_dir}/match_<id>/")


def main():
    parser = argparse.ArgumentParser(description="Dota 2 Ward Analysis and Visualization Tool")
    parser.add_argument("--match", type=int, help="Analyze a specific match ID")
    parser.add_argument("--file", type=str, help="Path to text file containing match IDs (one per line)")
    parser.add_argument("--output-dir", type=str, default="results",
                        help="Base directory for analysis results (default: results)")
    parser.add_argument("--map", type=str, default="map.png", help="Path to map image file")
    parser.add_argument("--bounds", type=str, default="expanded", choices=["expanded", "legacy"],
                        help="Map bounds mode: expanded (54-202 for 7.33+/7.42) or legacy (64-192 for pre-7.33)")

    args = parser.parse_args()

    print("=== Dota 2 Ward Analysis Tool ===")
    api = OpenDotaAPI()
    visualizer = DotaMapVisualizer(map_image_path=args.map, bound_mode=args.bounds)

    if args.match:
        analyze_and_visualize_match(api, visualizer, args.match, base_output_dir=args.output_dir)
    else:
        match_ids = load_match_ids(args.file)
        if match_ids:
            batch_process(match_ids, api, visualizer, base_output_dir=args.output_dir)
        else:
            print("No match IDs found. Provide --match <ID> or add match IDs to 'match_ids.txt'.")


if __name__ == "__main__":
    main()
