# Dota 2 Ward Analysis Tool

This project provides tools for fetching and visualizing ward placement data from Dota 2 matches using the OpenDota API.

## Features

- **OpenDota API Integration**: Fetch detailed match data including ward placements
- **Ward Visualization**: Plot ward locations on a Dota 2 map
- **Pattern Analysis**: Analyze ward placement patterns by team, type, and time
- **Heatmap Generation**: Create heatmaps showing popular ward locations
- **Multiple Data Sources**: Extract ward data from both objectives and match logs

## Installation

1. Clone or download this repository
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

Run the main application:

```bash
python main.py
```

The application provides several options:
1. Analyze a specific match by ID
2. Analyze recent public matches
3. Create example visualizations
4. Exit

## Usage Examples

### Analyzing a Specific Match

```python
from opendota_api import OpenDotaAPI
from map_visualizer import DotaMapVisualizer

# Initialize API client
api = OpenDotaAPI()
visualizer = DotaMapVisualizer()

# Fetch match data
match_id = 7000000000  # Replace with actual match ID
match_data = api.get_match_data(match_id)

# Extract ward data
ward_events = api.extract_ward_data(match_data)
ward_log_events = api.get_ward_events_from_log(match_data)
all_wards = ward_events + ward_log_events

# Create visualization
fig = visualizer.plot_wards(all_wards, title=f"Ward Placements - Match {match_id}")

# Analyze patterns
analysis = visualizer.analyze_ward_patterns(all_wards)
print(f"Total wards: {analysis['total_wards']}")
```

### Creating a Heatmap

```python
# Create a heatmap of all ward placements
heatmap_fig = visualizer.create_heatmap(all_wards, 
                                       title="Ward Placement Heatmap")

# Create heatmap for specific ward type
observer_heatmap = visualizer.create_heatmap(all_wards, 
                                           ward_type="observer",
                                           title="Observer Ward Heatmap")
```

## Understanding the Data

### OpenDota API Response

When you fetch match data from the OpenDota API, ward information can be found in several places:

1. **Objectives Array**: Contains ward placement events with coordinates
2. **Player Stats**: Contains aggregate ward counts per player
3. **Match Log**: May contain detailed event information

### Ward Data Structure

Each ward event contains:
- `type`: 'observer' or 'sentry'
- `team`: 'radiant' or 'dire'
- `x`, `y`: World coordinates on the Dota 2 map
- `time`: Game time when the ward was placed
- `player_slot`: Which player placed the ward

### Coordinate System

Dota 2 uses a coordinate system where:
- Map ranges from approximately -8000 to +8000 on both axes
- (0, 0) is the center of the map
- Positive Y is towards the top (Dire side)
- Positive X is towards the right

## API Rate Limits

The OpenDota API has rate limits:
- **Without API key**: 60 requests per minute
- **With API key**: 1200 requests per minute

To use an API key:

```python
api = OpenDotaAPI(api_key="your_api_key_here")
```

Get a free API key at: https://www.opendota.com/api-keys

## File Structure

```
wards_dota2/
├── main.py              # Main application with menu interface
├── opendota_api.py      # OpenDota API client
├── map_visualizer.py    # Ward visualization tools
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Limitations

1. **Replay Parsing**: Not all matches have parsed replay data, especially older matches
2. **Ward Coordinates**: Only matches with parsed replays contain exact ward coordinates
3. **API Availability**: Depends on OpenDota API uptime and rate limits

## Example Output

The tool generates:
- Scatter plots showing individual ward placements
- Heatmaps showing popular ward locations
- Statistical analysis of ward patterns
- PNG files saved locally for further use

## Contributing

Feel free to contribute by:
- Adding new visualization types
- Improving coordinate normalization
- Adding more detailed analysis features
- Supporting additional data sources

## License

This project is for educational purposes. Please respect OpenDota's API terms of service.

## Troubleshooting

### "No ward data found"
- The match replay may not be parsed
- Try a more recent match ID
- Check if the match exists

### Import errors
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Check your Python version (3.7+ recommended)

### Map image not loading
- The tool will download a map image automatically
- If download fails, it will use a basic grid background
- You can manually provide a map image path