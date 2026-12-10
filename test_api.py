"""
Quick test script to demonstrate OpenDota API ward analysis.
This script fetches data from a real match and shows how to extract ward information.
"""

import requests
import json
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict

def test_opendota_api():
    """
    Test the OpenDota API with a real match.
    """
    print("Testing OpenDota API...")
    
    # Try a few different match IDs to find one with data
    test_matches = [
        7000000000,  # Recent match ID range
        6900000000,
        6800000000,
        6700000000,
        6600000000
    ]
    
    for match_id in test_matches:
        print(f"\nTrying match {match_id}...")
        
        try:
            url = f"https://api.opendota.com/api/matches/{match_id}"
            response = requests.get(url, timeout=10)
            
            if response.status_code == 200:
                match_data = response.json()
                
                print(f"✓ Match found!")
                print(f"  Duration: {match_data.get('duration', 0)} seconds")
                print(f"  Radiant win: {match_data.get('radiant_win', 'Unknown')}")
                print(f"  Game mode: {match_data.get('game_mode', 'Unknown')}")
                
                # Check for objectives data
                if 'objectives' in match_data:
                    objectives = match_data['objectives']
                    print(f"  Objectives found: {len(objectives)}")
                    
                    # Look for ward-related objectives
                    ward_objectives = []
                    for obj in objectives:
                        obj_type = obj.get('type', '').lower()
                        if 'ward' in obj_type:
                            ward_objectives.append(obj)
                    
                    print(f"  Ward objectives: {len(ward_objectives)}")
                    
                    if ward_objectives:
                        print(f"  Sample ward objective:")
                        sample = ward_objectives[0]
                        print(f"    Type: {sample.get('type')}")
                        print(f"    Time: {sample.get('time')}s")
                        print(f"    Player: {sample.get('player_slot')}")
                        if 'x' in sample and 'y' in sample:
                            print(f"    Position: ({sample['x']}, {sample['y']})")
                        
                        return match_data, ward_objectives
                
                # Check if replay is parsed
                if 'radiant_gold_adv' in match_data:
                    print("  ✓ Replay is parsed (has detailed data)")
                else:
                    print("  ✗ Replay not parsed (limited data)")
                
                # Check player data for ward counts
                if 'players' in match_data:
                    total_obs = sum(p.get('obs_placed', 0) for p in match_data['players'])
                    total_sen = sum(p.get('sen_placed', 0) for p in match_data['players'])
                    print(f"  Total observer wards: {total_obs}")
                    print(f"  Total sentry wards: {total_sen}")
                    
                    if total_obs > 0 or total_sen > 0:
                        return match_data, []
                
            else:
                print(f"  HTTP {response.status_code}: Match not found")
                
        except Exception as e:
            print(f"  Error: {e}")
    
    print("\nNo suitable match found with ward data.")
    return None, []

def create_simple_visualization(ward_data: List[Dict]):
    """
    Create a simple visualization of ward placements.
    """
    if not ward_data:
        print("No ward data to visualize")
        return
    
    print(f"\nCreating visualization for {len(ward_data)} wards...")
    
    # Extract coordinates
    x_coords = []
    y_coords = []
    colors = []
    markers = []
    
    for ward in ward_data:
        if ward.get('x') is not None and ward.get('y') is not None:
            x_coords.append(ward['x'])
            y_coords.append(ward['y'])
            
            # Color by team (assuming player_slot determines team)
            player_slot = ward.get('player_slot', 0)
            if player_slot < 5:
                colors.append('green')  # Radiant
            else:
                colors.append('red')    # Dire
            
            # Marker by type
            ward_type = ward.get('type', '').lower()
            if 'observer' in ward_type:
                markers.append('o')  # Circle
            else:
                markers.append('s')  # Square
    
    if not x_coords:
        print("No ward coordinates found")
        return
    
    # Create the plot
    plt.figure(figsize=(10, 10))
    
    # Plot wards
    for i in range(len(x_coords)):
        plt.scatter(x_coords[i], y_coords[i], 
                   c=colors[i], marker=markers[i], 
                   s=100, edgecolors='black', linewidth=1)
    
    # Add grid and labels
    plt.grid(True, alpha=0.3)
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.title('Ward Placements on Dota 2 Map')
    
    # Add legend
    plt.scatter([], [], c='green', marker='o', s=100, label='Radiant Observer')
    plt.scatter([], [], c='green', marker='s', s=100, label='Radiant Sentry')
    plt.scatter([], [], c='red', marker='o', s=100, label='Dire Observer')
    plt.scatter([], [], c='red', marker='s', s=100, label='Dire Sentry')
    plt.legend()
    
    # Set equal aspect ratio
    plt.axis('equal')
    
    # Add map boundaries (approximate)
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    plt.axvline(x=0, color='black', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig('test_wards.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("Visualization saved as 'test_wards.png'")

def analyze_match_data(match_data: Dict):
    """
    Analyze and display information about a match.
    """
    print("\n=== Match Analysis ===")
    
    # Basic match info
    duration_minutes = match_data.get('duration', 0) // 60
    print(f"Match Duration: {duration_minutes} minutes")
    print(f"Radiant Victory: {match_data.get('radiant_win', False)}")
    
    # Player ward statistics
    if 'players' in match_data:
        print("\nWard Statistics by Player:")
        print("Player | Team | Obs Placed | Sen Placed | Obs Kills | Sen Kills")
        print("-" * 60)
        
        for i, player in enumerate(match_data['players']):
            team = "Radiant" if i < 5 else "Dire   "
            obs_placed = player.get('obs_placed', 0)
            sen_placed = player.get('sen_placed', 0)
            obs_killed = player.get('observer_kills', 0)
            sen_killed = player.get('sentry_kills', 0)
            
            print(f"  {i:2d}   | {team} |     {obs_placed:2d}     |     {sen_placed:2d}     |    {obs_killed:2d}     |    {sen_killed:2d}")
        
        # Team totals
        radiant_obs = sum(p.get('obs_placed', 0) for p in match_data['players'][:5])
        dire_obs = sum(p.get('obs_placed', 0) for p in match_data['players'][5:])
        radiant_sen = sum(p.get('sen_placed', 0) for p in match_data['players'][:5])
        dire_sen = sum(p.get('sen_placed', 0) for p in match_data['players'][5:])
        
        print("-" * 60)
        print(f"Radiant Total: {radiant_obs} obs, {radiant_sen} sen")
        print(f"Dire Total:    {dire_obs} obs, {dire_sen} sen")

def main():
    """
    Main test function.
    """
    print("OpenDota API Ward Analysis Test")
    print("=" * 40)
    
    # Test the API
    match_data, ward_objectives = test_opendota_api()
    
    if match_data:
        # Analyze the match
        analyze_match_data(match_data)
        
        # Try to visualize wards if we have coordinate data
        if ward_objectives:
            create_simple_visualization(ward_objectives)
        else:
            print("\nNo ward coordinate data found in this match.")
            print("This is normal for many matches as not all replays are parsed.")
            print("Try running the full application (main.py) to find matches with parsed data.")
    
    print("\nTest completed!")
    print("\nNext steps:")
    print("1. Run 'python main.py' for the full interactive application")
    print("2. Run 'python examples.py' to see more examples")
    print("3. Look for more recent match IDs at https://www.opendota.com/")

if __name__ == "__main__":
    main()