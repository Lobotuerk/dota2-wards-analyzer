"""
Example script showing how to work with ward data from the OpenDota API.
Demonstrates extracting authentic ward placements and creating map visualizations.
"""

from opendota_api import OpenDotaAPI
from map_visualizer import DotaMapVisualizer
import json


def example_match_analysis():
    """
    Example of analyzing a real match from match_ids.txt.
    """
    print("=== Example: Analyzing Match Ward Data ===")

    api = OpenDotaAPI()
    match_id = 8503709383  # Real match with parsed replay

    print(f"Fetching data for match {match_id}...")
    match_data = api.get_match_data(match_id)

    if not match_data:
        print(f"Could not fetch data for match {match_id}")
        return

    print(f"Match found! Duration: {match_data.get('duration', 0) // 60} minutes")

    ward_events = api.extract_ward_data(match_data)
    print(f"Extracted {len(ward_events)} authentic ward events from players.")

    if ward_events:
        print("\nSample Observer Ward:")
        obs = [w for w in ward_events if w['type'] == 'observer']
        if obs:
            print(json.dumps(obs[0], indent=2))

        print("\nSample Sentry Ward:")
        sen = [w for w in ward_events if w['type'] == 'sentry']
        if sen:
            print(json.dumps(sen[0], indent=2))

    print("\n" + "=" * 50)


def example_data_structure():
    """
    Show what the ward data structure looks like in OpenDota.
    """
    print("=== Example: Ward Data Structure ===")

    sample = [
        {
            'match_id': 8503709383,
            'type': 'observer',
            'team': 'radiant',
            'player_slot': 0,
            'account_id': 139160605,
            'hero_id': 63,
            'time': 23,
            'x': 110.0,
            'y': 171.9,
            'z': 129,
            'ehandle': 15420127,
            'lifespan': 360,
            'dewarded': False,
            'attacker': 'npc_dota_hero_weaver'
        },
        {
            'match_id': 8503709383,
            'type': 'observer',
            'team': 'dire',
            'player_slot': 132,
            'account_id': 175149259,
            'hero_id': 128,
            'time': 491,
            'x': 149.4,
            'y': 129.7,
            'z': 128,
            'ehandle': 16174368,
            'lifespan': 115,
            'dewarded': True,
            'attacker': 'npc_dota_hero_disruptor'
        }
    ]

    print("Authentic OpenDota Ward Event Schema:")
    print(json.dumps(sample, indent=2))

    print("\nOpenDota Coordinate System:")
    print("- Units: Source 2 floating-point cell coordinates: cell + (vec / 128.0)")
    print("- Standard playable range: [64.0, 192.0] (span: 128 cells)")
    print("- Map center (River): (128.0, 128.0)")
    print("- Bottom-left (Radiant fountain): (~64, ~64)")
    print("- Top-right (Dire fountain): (~192, ~192)")

    print("\n" + "=" * 50)


def example_visualization():
    """
    Example of creating visualizations with real cell coordinates.
    """
    print("=== Example: Creating Visualizations ===")

    sample_wards = [
        # Early game Radiant wards (top lane and bot safe lane)
        {'type': 'observer', 'team': 'radiant', 'x': 110.0, 'y': 171.9, 'time': 23, 'dewarded': False},
        {'type': 'observer', 'team': 'radiant', 'x': 163.1, 'y': 88.9, 'time': 120, 'dewarded': False},

        # Mid game Dire aggressive wards
        {'type': 'observer', 'team': 'dire', 'x': 125.7, 'y': 128.0, 'time': 800, 'dewarded': True},
        {'type': 'sentry', 'team': 'dire', 'x': 119.9, 'y': 123.3, 'time': 850, 'dewarded': False},

        # Late game high ground wards
        {'type': 'observer', 'team': 'radiant', 'x': 173.8, 'y': 99.9, 'time': 1800, 'dewarded': False},
        {'type': 'sentry', 'team': 'radiant', 'x': 83.1, 'y': 160.2, 'time': 1850, 'dewarded': False},
    ]

    visualizer = DotaMapVisualizer(map_image_path="map.png")

    print("Creating ward placement visualization...")
    visualizer.plot_wards(sample_wards,
                          title="Sample Dota 2 Ward Placements",
                          save_path="sample_wards.png",
                          show_dewards=True,
                          show_plot=False)

    print("Creating ward heatmap...")
    visualizer.create_heatmap(sample_wards,
                              title="Sample Ward Density Heatmap",
                              save_path="example_heatmap.png")

    analysis = visualizer.analyze_ward_patterns(sample_wards)
    print("\nWard Analysis Results:")
    print(f"Total wards: {analysis['total_wards']}")
    print(f"By type: {analysis['by_type']}")
    print(f"By team: {analysis['by_team']}")
    print(f"Dewarded count: {analysis['dewarded_count']} ({analysis['deward_rate']*100:.1f}%)")

    print("\nVisualizations saved as 'sample_wards.png' and 'example_heatmap.png'")
    print("\n" + "=" * 50)


def main():
    print("Dota 2 Ward Analysis - Example Script\n")
    example_data_structure()
    example_visualization()
    # Uncomment to run API test with live match:
    # example_match_analysis()


if __name__ == "__main__":
    main()
