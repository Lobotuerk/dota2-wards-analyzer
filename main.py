"""
Main application for fetching and visualizing Dota 2 ward placement data.
This script loads match IDs from a file and creates visualizations for each match.
"""

from opendota_api import OpenDotaAPI
from map_visualizer import DotaMapVisualizer
import json
import time
import random
from typing import List, Dict

def main():
    """
    Main function to process match IDs from file and create visualizations.
    """
    print("=== Dota 2 Ward Analysis Tool ===")
    print()
    
    # Initialize API client and visualizer
    api = OpenDotaAPI()
    visualizer = DotaMapVisualizer()  # Will use map.png by default
    
    # Load match IDs from file
    match_ids = load_match_ids()
    if not match_ids:
        print("No match IDs found. Please add match IDs to 'ids.txt' or 'match_ids.txt'")
        return
    
    print(f"Found {len(match_ids)} match IDs to process")
    
    # Process each match ID
    successful_analyses = 0
    for i, match_id in enumerate(match_ids, 1):
        print(f"\n[{i}/{len(match_ids)}] Processing match {match_id}...")
        
        success = analyze_and_visualize_match(api, visualizer, match_id)
        if success:
            successful_analyses += 1
        
        # Be respectful to the API - add delay between requests
        if i < len(match_ids):
            time.sleep(1)
    
    print(f"\n=== Summary ===")
    print(f"Processed {len(match_ids)} matches")
    print(f"Successfully analyzed {successful_analyses} matches")
    print(f"Visualizations saved as 'match_<id>_wards.png'")

def get_team_display_name(match_data: Dict, team: str) -> str:
    """
    Get display name for a team.
    
    Args:
        match_data: Match data
        team: 'radiant' or 'dire'
        
    Returns:
        Team display name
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

def load_match_ids() -> List[int]:
    """
    Load match IDs from ids.txt or match_ids.txt file.
    
    Returns:
        List of match IDs
    """
    match_ids = []
    
    # Try different filenames
    filenames = ['ids.txt', 'match_ids.txt']
    
    for filename in filenames:
        try:
            with open(filename, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line and line.isdigit():
                        match_ids.append(int(line))
            
            if match_ids:
                print(f"Loaded {len(match_ids)} match IDs from {filename}")
                break
                
        except FileNotFoundError:
            continue
        except Exception as e:
            print(f"Error reading {filename}: {e}")
    
    return match_ids

def analyze_and_visualize_match(api: OpenDotaAPI, visualizer: DotaMapVisualizer, match_id: int) -> bool:
    """
    Analyze a single match and create visualization.
    
    Args:
        api: OpenDota API client
        visualizer: Map visualizer
        match_id: Match ID to analyze
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # Fetch match data
        match_data = api.get_match_data(match_id)
        
        if not match_data:
            print(f"  ✗ Failed to fetch data for match {match_id}")
            return False
        
        # Extract match info
        duration_minutes = match_data.get('duration', 0) // 60
        radiant_win = match_data.get('radiant_win', False)
        
        print(f"  ✓ Match found - {duration_minutes}m, {'Radiant' if radiant_win else 'Dire'} victory")
        
        # Extract ward data
        ward_events = api.extract_ward_data(match_data)
        ward_log_events = api.get_ward_events_from_log(match_data)
        
        # Combine all ward data
        all_wards = ward_events + ward_log_events
        
        # Also extract ward data from player statistics if no coordinate data available
        if not all_wards:
            all_wards = extract_ward_data_from_players(match_data)
        
        if not all_wards:
            print(f"  ✗ No ward data found (replay may not be parsed)")
            return False
        
        print(f"  ✓ Found {len(all_wards)} ward placements")
        
        # Create regular visualization
        title = f"All Ward Placements - Match {match_id}"
        filename = f"match_{match_id}_wards.png"
        
        # Get team names for title
        radiant_name = get_team_display_name(match_data, 'radiant')
        dire_name = get_team_display_name(match_data, 'dire')
        title_with_teams = f"Ward Placements - {radiant_name} vs {dire_name}"
        
        fig = visualizer.plot_wards(all_wards, title=title_with_teams, save_path=filename, show_plot=False)
        
        # Create time-based visualizations (pre and post 6 minutes)
        pre_fig, post_fig = visualizer.plot_wards_by_time(
            all_wards, match_data, 
            time_threshold=360,  # 6 minutes
            save_prefix=f"match_{match_id}"
        )
        
        # Create analysis
        analysis = visualizer.analyze_ward_patterns(all_wards)
        
        # Save analysis to text file
        save_analysis_to_file(match_id, match_data, analysis, all_wards)
        
        print(f"  ✓ Visualizations saved:")
        print(f"    - {filename}")
        print(f"    - match_{match_id}_pre6min.png")
        print(f"    - match_{match_id}_post6min.png")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Error processing match {match_id}: {e}")
        return False

def extract_ward_data_from_players(match_data: Dict) -> List[Dict]:
    """
    Extract ward placement data from player statistics when coordinate data is not available.
    This creates approximate ward data for visualization purposes.
    
    Args:
        match_data: Complete match data
        
    Returns:
        List of simulated ward events
    """
    ward_events = []
    
    if 'players' not in match_data:
        return ward_events
    
    # Generate approximate ward placements based on player statistics
    for i, player in enumerate(match_data['players']):
        team = 'radiant' if i < 5 else 'dire'
        obs_placed = player.get('obs_placed', 0)
        sen_placed = player.get('sen_placed', 0)
        
        # Create simulated ward placements with random but team-appropriate coordinates
        import random
        random.seed(match_data.get('match_id', 12345) + i)  # Consistent random for same match
        
        # Generate observer wards
        for j in range(obs_placed):
            if team == 'radiant':
                # Radiant side of map (negative Y bias)
                x = random.randint(-6000, 2000)
                y = random.randint(-6000, 2000)
            else:
                # Dire side of map (positive Y bias)
                x = random.randint(-2000, 6000)
                y = random.randint(-2000, 6000)
            
            ward_events.append({
                'type': 'observer',
                'team': team,
                'x': x,
                'y': y,
                'time': random.randint(0, match_data.get('duration', 3600)),
                'player_slot': i
            })
        
        # Generate sentry wards
        for j in range(sen_placed):
            if team == 'radiant':
                x = random.randint(-6000, 2000)
                y = random.randint(-6000, 2000)
            else:
                x = random.randint(-2000, 6000)
                y = random.randint(-2000, 6000)
            
            ward_events.append({
                'type': 'sentry',
                'team': team,
                'x': x,
                'y': y,
                'time': random.randint(0, match_data.get('duration', 3600)),
                'player_slot': i
            })
    
    return ward_events

def save_analysis_to_file(match_id: int, match_data: Dict, analysis: Dict, ward_events: List[Dict]):
    """
    Save detailed analysis to a text file.
    
    Args:
        match_id: Match ID
        match_data: Full match data
        analysis: Ward analysis results
        ward_events: List of ward events
    """
    filename = f"match_{match_id}_analysis.txt"
    
    try:
        with open(filename, 'w') as f:
            f.write(f"=== Ward Analysis for Match {match_id} ===\n\n")
            
            # Match info
            duration_minutes = match_data.get('duration', 0) // 60
            radiant_win = match_data.get('radiant_win', False)
            f.write(f"Match Duration: {duration_minutes} minutes\n")
            f.write(f"Winner: {'Radiant' if radiant_win else 'Dire'}\n")
            f.write(f"Game Mode: {match_data.get('game_mode', 'Unknown')}\n\n")
            
            # Ward statistics
            f.write(f"Total Wards Placed: {analysis['total_wards']}\n\n")
            
            f.write("By Type:\n")
            for ward_type, count in analysis['by_type'].items():
                f.write(f"  {ward_type.title()}: {count}\n")
            f.write("\n")
            
            f.write("By Team:\n")
            for team, count in analysis['by_team'].items():
                f.write(f"  {team.title()}: {count}\n")
            f.write("\n")
            
            if analysis['by_time']:
                f.write("By Time Period (5-minute intervals):\n")
                for time_period, count in sorted(analysis['by_time'].items()):
                    f.write(f"  {time_period}-{time_period+5} min: {count} wards\n")
                f.write("\n")
            
            # Player statistics if available
            if 'players' in match_data:
                f.write("Player Ward Statistics:\n")
                f.write("Player | Team    | Obs Placed | Sen Placed | Obs Kills | Sen Kills\n")
                f.write("-" * 65 + "\n")
                
                for i, player in enumerate(match_data['players']):
                    team = "Radiant" if i < 5 else "Dire   "
                    obs_placed = player.get('obs_placed', 0)
                    sen_placed = player.get('sen_placed', 0)
                    obs_killed = player.get('observer_kills', 0)
                    sen_killed = player.get('sentry_kills', 0)
                    
                    f.write(f"  {i:2d}   | {team} |     {obs_placed:2d}     |     {sen_placed:2d}     |    {obs_killed:2d}     |    {sen_killed:2d}\n")
        
        print(f"  ✓ Analysis saved as {filename}")
        
    except Exception as e:
        print(f"  ✗ Error saving analysis: {e}")

def analyze_specific_match(api: OpenDotaAPI, visualizer: DotaMapVisualizer):
    """
    Analyze ward placements for a specific match.
    """
    match_id = input("Enter match ID: ").strip()
    
    if not match_id.isdigit():
        print("Invalid match ID. Please enter a numeric value.")
        return
    
    match_id = int(match_id)
    print(f"\nFetching data for match {match_id}...")
    
    match_data = api.get_match_data(match_id)
    
    if not match_data:
        print("Failed to fetch match data. Please check the match ID.")
        return
    
    print(f"Match found!")
    print(f"Duration: {match_data.get('duration', 0) // 60} minutes")
    print(f"Radiant win: {'Yes' if match_data.get('radiant_win', False) else 'No'}")
    
    # Extract ward data
    ward_events = api.extract_ward_data(match_data)
    ward_log_events = api.get_ward_events_from_log(match_data)
    
    # Combine both sources of ward data
    all_wards = ward_events + ward_log_events
    
    if not all_wards:
        print("No ward placement data found for this match.")
        print("This might be because:")
        print("- The match replay hasn't been parsed")
        print("- The match is too old")
        print("- The match data doesn't include detailed events")
        return
    
    print(f"Found {len(all_wards)} ward placements")
    
    # Analyze the data
    analysis = visualizer.analyze_ward_patterns(all_wards)
    print_analysis(analysis)
    
    # Create visualization
    title = f"Ward Placements - Match {match_id}"
    fig = visualizer.plot_wards(all_wards, title=title, save_path=f"match_{match_id}_wards.png")
    
    # Create heatmap
    heatmap_fig = visualizer.create_heatmap(all_wards, title=f"Ward Heatmap - Match {match_id}")
    
    print(f"Visualizations saved as match_{match_id}_wards.png")

def analyze_recent_matches(api: OpenDotaAPI, visualizer: DotaMapVisualizer):
    """
    Analyze ward placements from recent matches.
    """
    print("Fetching recent matches...")
    recent_matches = api.get_recent_matches(limit=5)
    
    if not recent_matches:
        print("Failed to fetch recent matches.")
        return
    
    all_wards = []
    successful_matches = 0
    
    for match in recent_matches:
        match_id = match['match_id']
        print(f"Analyzing match {match_id}...")
        
        match_data = api.get_match_data(match_id)
        if match_data:
            ward_events = api.extract_ward_data(match_data)
            ward_log_events = api.get_ward_events_from_log(match_data)
            match_wards = ward_events + ward_log_events
            
            if match_wards:
                all_wards.extend(match_wards)
                successful_matches += 1
                print(f"  Found {len(match_wards)} wards")
            else:
                print("  No ward data found")
        
        # Be respectful to the API
        time.sleep(1)
    
    if not all_wards:
        print("No ward data found in recent matches.")
        return
    
    print(f"\nTotal analysis:")
    print(f"Analyzed {successful_matches} matches")
    print(f"Found {len(all_wards)} total ward placements")
    
    # Analyze patterns
    analysis = visualizer.analyze_ward_patterns(all_wards)
    print_analysis(analysis)
    
    # Create visualizations
    fig = visualizer.plot_wards(all_wards, title="Recent Matches - Ward Placements", 
                               save_path="recent_matches_wards.png")
    
    heatmap_fig = visualizer.create_heatmap(all_wards, title="Recent Matches - Ward Heatmap")

def create_example_visualization(visualizer: DotaMapVisualizer):
    """
    Create an example visualization with sample data.
    """
    print("Creating example visualization with sample ward data...")
    
    # Create comprehensive sample data
    example_wards = [
        # Early game wards
        {'type': 'observer', 'team': 'radiant', 'x': -2000, 'y': -2000, 'time': 0},
        {'type': 'observer', 'team': 'radiant', 'x': -3000, 'y': -1000, 'time': 30},
        {'type': 'observer', 'team': 'dire', 'x': 2000, 'y': 2000, 'time': 0},
        {'type': 'observer', 'team': 'dire', 'x': 3000, 'y': 1000, 'time': 45},
        
        # Mid game wards
        {'type': 'sentry', 'team': 'radiant', 'x': -1000, 'y': 1000, 'time': 600},
        {'type': 'sentry', 'team': 'radiant', 'x': 0, 'y': 2000, 'time': 650},
        {'type': 'sentry', 'team': 'dire', 'x': 1000, 'y': -1000, 'time': 620},
        {'type': 'sentry', 'team': 'dire', 'x': 0, 'y': -2000, 'time': 680},
        
        # Late game wards
        {'type': 'observer', 'team': 'radiant', 'x': -4000, 'y': 0, 'time': 1800},
        {'type': 'observer', 'team': 'radiant', 'x': 0, 'y': 4000, 'time': 1850},
        {'type': 'observer', 'team': 'dire', 'x': 4000, 'y': 0, 'time': 1820},
        {'type': 'observer', 'team': 'dire', 'x': 0, 'y': -4000, 'time': 1870},
        
        # Roshan area wards
        {'type': 'observer', 'team': 'radiant', 'x': -2500, 'y': 1800, 'time': 1200},
        {'type': 'sentry', 'team': 'dire', 'x': -2300, 'y': 1600, 'time': 1250},
    ]
    
    # Create basic visualization
    fig = visualizer.plot_wards(example_wards, title="Example Ward Placements", 
                               save_path="example_wards.png")
    
    # Create heatmap
    heatmap_fig = visualizer.create_heatmap(example_wards, title="Example Ward Heatmap")
    
    # Analyze patterns
    analysis = visualizer.analyze_ward_patterns(example_wards)
    print_analysis(analysis)
    
    print("Example visualization saved as example_wards.png")

def print_analysis(analysis: Dict):
    """
    Print ward placement analysis results.
    """
    print("\n=== Ward Placement Analysis ===")
    print(f"Total wards placed: {analysis['total_wards']}")
    
    print("\nBy type:")
    for ward_type, count in analysis['by_type'].items():
        print(f"  {ward_type.title()}: {count}")
    
    print("\nBy team:")
    for team, count in analysis['by_team'].items():
        print(f"  {team.title()}: {count}")
    
    if analysis['by_time']:
        print("\nBy time period (minutes):")
        for time_period, count in sorted(analysis['by_time'].items()):
            print(f"  {time_period}-{time_period+5} min: {count}")
    
    print("=" * 35)

if __name__ == "__main__":
    main()