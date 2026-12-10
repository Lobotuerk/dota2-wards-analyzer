"""
Quick test script to verify OpenDota API client and ward extraction on a real match.
"""

from opendota_api import OpenDotaAPI
from map_visualizer import DotaMapVisualizer


def main():
    print("Testing OpenDota API ward extraction with match 8503709383...")
    api = OpenDotaAPI()
    visualizer = DotaMapVisualizer(map_image_path="map.png")

    match_id = 8503709383
    match_data = api.get_match_data(match_id)

    if not match_data:
        print("✗ Failed to fetch match data.")
        return

    duration = match_data.get('duration', 0) // 60
    radiant_win = match_data.get('radiant_win', False)
    print(f"✓ Match {match_id}: {duration}m, {'Radiant' if radiant_win else 'Dire'} victory")

    wards = api.extract_ward_data(match_data)
    print(f"✓ Extracted {len(wards)} authentic ward events:")

    obs = [w for w in wards if w['type'] == 'observer']
    sen = [w for w in wards if w['type'] == 'sentry']
    dewarded = [w for w in wards if w.get('dewarded')]

    print(f"  - Observers: {len(obs)}")
    print(f"  - Sentries:  {len(sen)}")
    print(f"  - Dewarded:  {len(dewarded)} ({len(dewarded)/len(wards)*100:.1f}%)")

    # Generate a verification plot
    fig = visualizer.plot_wards(wards, title=f"Test Verification - Match {match_id}",
                               save_path="test_wards.png", show_plot=False)
    print("✓ Verification plot saved as 'test_wards.png'")


if __name__ == "__main__":
    main()
