"""
Example script showing how to work with ward data from the OpenDota API.
This demonstrates different ways to fetch and process ward placement information.
"""

from opendota_api import OpenDotaAPI
from map_visualizer import DotaMapVisualizer
import json

def example_match_analysis():
    """
    Example of analyzing a specific match for ward placements.
    """
    print("=== Example: Analyzing Specific Match ===")
    
    # Initialize API
    api = OpenDotaAPI()
    
    # Example match IDs (these are real match IDs, but may be old)
    example_matches = [
        6000000000,  # Example match
        5000000000,  # Another example
        7000000000,  # More recent example
    ]
    
    for match_id in example_matches:
        print(f"\nTrying match {match_id}...")
        
        # Fetch match data
        match_data = api.get_match_data(match_id)
        
        if not match_data:
            print(f"Could not fetch data for match {match_id}")
            continue
        
        print(f"Match found! Duration: {match_data.get('duration', 0)} seconds")
        
        # Check what data is available
        has_objectives = 'objectives' in match_data
        has_radiant_gold = 'radiant_gold_adv' in match_data
        
        print(f"Has objectives data: {has_objectives}")
        print(f"Has parsed replay data: {has_radiant_gold}")
        
        if has_objectives:
            objectives = match_data['objectives']
            print(f"Number of objectives: {len(objectives)}")
            
            # Look for ward-related objectives
            ward_objectives = [obj for obj in objectives if 'ward' in obj.get('type', '').lower()]
            print(f"Ward-related objectives: {len(ward_objectives)}")
            
            if ward_objectives:
                print("Sample ward objective:")
                print(json.dumps(ward_objectives[0], indent=2))
                break
        
        # Try to extract ward data
        ward_events = api.extract_ward_data(match_data)
        ward_log_events = api.get_ward_events_from_log(match_data)
        
        print(f"Ward events from objectives: {len(ward_events)}")
        print(f"Ward events from log: {len(ward_log_events)}")
        
        if ward_events or ward_log_events:
            print("Found ward data! This match can be used for analysis.")
            break
    
    print("\n" + "="*50)

def example_data_structure():
    """
    Show what the ward data structure looks like.
    """
    print("=== Example: Ward Data Structure ===")
    
    # This is what ward data looks like after processing
    example_ward_data = [
        {
            'type': 'observer',           # Type of ward
            'team': 'radiant',           # Which team placed it
            'x': -2000,                  # X coordinate on map
            'y': -1500,                  # Y coordinate on map
            'time': 300,                 # Game time in seconds (5 minutes)
            'player_slot': 0             # Which player placed it
        },
        {
            'type': 'sentry',
            'team': 'dire',
            'x': 2500,
            'y': 1800,
            'time': 420,                 # 7 minutes
            'player_slot': 5
        }
    ]
    
    print("Ward data structure:")
    print(json.dumps(example_ward_data, indent=2))
    
    # Show coordinate system
    print("\nDota 2 Coordinate System:")
    print("- Map center: (0, 0)")
    print("- Map range: approximately -8000 to +8000 on both axes")
    print("- Positive Y: towards Dire side (top)")
    print("- Negative Y: towards Radiant side (bottom)")
    print("- Positive X: towards right")
    print("- Negative X: towards left")
    
    print("\n" + "="*50)

def example_visualization():
    """
    Example of creating visualizations with sample data.
    """
    print("=== Example: Creating Visualizations ===")
    
    # Create sample ward data representing a typical game
    sample_wards = [
        # Early game - starting wards
        {'type': 'observer', 'team': 'radiant', 'x': -2000, 'y': -2000, 'time': 0},
        {'type': 'observer', 'team': 'radiant', 'x': -3500, 'y': -1000, 'time': 30},
        {'type': 'observer', 'team': 'dire', 'x': 2000, 'y': 2000, 'time': 0},
        {'type': 'observer', 'team': 'dire', 'x': 3500, 'y': 1000, 'time': 45},
        
        # Lane wards
        {'type': 'observer', 'team': 'radiant', 'x': -4500, 'y': 0, 'time': 120},
        {'type': 'observer', 'team': 'dire', 'x': 4500, 'y': 0, 'time': 150},
        
        # Mid game - more strategic placement
        {'type': 'sentry', 'team': 'radiant', 'x': -1000, 'y': 1000, 'time': 600},
        {'type': 'sentry', 'team': 'dire', 'x': 1000, 'y': -1000, 'time': 620},
        
        # Roshan area wards
        {'type': 'observer', 'team': 'radiant', 'x': -2500, 'y': 1800, 'time': 1200},
        {'type': 'sentry', 'team': 'dire', 'x': -2300, 'y': 1600, 'time': 1250},
        
        # High ground wards
        {'type': 'observer', 'team': 'radiant', 'x': 0, 'y': 3000, 'time': 1800},
        {'type': 'observer', 'team': 'dire', 'x': 0, 'y': -3000, 'time': 1820},
        
        # Late game aggressive wards
        {'type': 'observer', 'team': 'radiant', 'x': 3000, 'y': 2000, 'time': 2400},
        {'type': 'sentry', 'team': 'radiant', 'x': 2800, 'y': 1800, 'time': 2450},
    ]
    
    # Initialize visualizer
    visualizer = DotaMapVisualizer()
    
    print("Creating ward placement visualization...")
    fig = visualizer.plot_wards(sample_wards, 
                               title="Sample Game - Ward Placements",
                               save_path="sample_wards.png",
                               show_plot=False)
    
    print("Creating ward heatmap...")
    heatmap_fig = visualizer.create_heatmap(sample_wards, 
                                          title="Sample Game - Ward Heatmap")
    
    # Create separate heatmaps for each team
    print("Creating team-specific heatmaps...")
    radiant_heatmap = visualizer.create_heatmap(sample_wards, 
                                              team="radiant",
                                              title="Radiant Ward Heatmap")
    
    dire_heatmap = visualizer.create_heatmap(sample_wards, 
                                           team="dire", 
                                           title="Dire Ward Heatmap")
    
    # Analyze the ward patterns
    analysis = visualizer.analyze_ward_patterns(sample_wards)
    
    print("\nWard Analysis Results:")
    print(f"Total wards: {analysis['total_wards']}")
    print(f"By type: {analysis['by_type']}")
    print(f"By team: {analysis['by_team']}")
    print(f"By time period: {analysis['by_time']}")
    
    print("\nVisualization saved as 'sample_wards.png'")
    print("\n" + "="*50)

def example_api_usage():
    """
    Example of different ways to use the OpenDota API.
    """
    print("=== Example: API Usage Patterns ===")
    
    api = OpenDotaAPI()
    
    # 1. Get recent matches
    print("1. Getting recent public matches...")
    recent_matches = api.get_recent_matches(limit=3)
    
    if recent_matches:
        print(f"Found {len(recent_matches)} recent matches:")
        for match in recent_matches:
            print(f"  Match {match['match_id']}: Duration {match.get('duration', 0)}s")
    
    # 2. Search for specific types of matches
    print("\n2. Searching for matches...")
    # Note: This might not work without proper parameters
    try:
        search_results = api.search_matches()
        print(f"Search returned {len(search_results)} results")
    except Exception as e:
        print(f"Search not available: {e}")
    
    print("\n" + "="*50)

def main():
    """
    Run all examples.
    """
    print("Running OpenDota API Ward Analysis Examples")
    print("=" * 60)
    
    # Run examples
    example_data_structure()
    example_visualization()
    example_api_usage()
    example_match_analysis()
    
    print("\nAll examples completed!")
    print("\nNext steps:")
    print("1. Run 'python main.py' for the interactive application")
    print("2. Try with real match IDs from recent games")
    print("3. Experiment with different visualization options")

if __name__ == "__main__":
    main()