import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
import requests
from io import BytesIO
from typing import List, Dict, Tuple, Optional
import json

class DotaMapVisualizer:
    """
    A class for visualizing ward placements on a Dota 2 map.
    """
    
    # Dota 2 map dimensions (approximate)
    MAP_WIDTH = 16384
    MAP_HEIGHT = 16384
    MAP_CENTER_X = MAP_WIDTH // 2
    MAP_CENTER_Y = MAP_HEIGHT // 2
    
    # Colors for different ward types and teams
    COLORS = {
        'observer': {
            'radiant': '#00FF00',  # Green
            'dire': '#FF0000'      # Red
        },
        'sentry': {
            'radiant': '#00FFFF',  # Cyan
            'dire': '#FF00FF'      # Magenta
        }
    }
    
    def __init__(self, map_image_path: Optional[str] = "map.png"):
        """
        Initialize the map visualizer.
        
        Args:
            map_image_path: Path to the Dota 2 map image (defaults to "map.png")
        """
        self.map_image_path = map_image_path
        self.map_image = None
        
        if map_image_path:
            self.load_map_image(map_image_path)
    
    def load_map_image(self, image_path: str) -> bool:
        """
        Load the Dota 2 map image.
        
        Args:
            image_path: Path to the map image file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            self.map_image = Image.open(image_path)
            return True
        except Exception as e:
            print(f"Error loading map image: {e}")
            return False
    
    def download_map_image(self, save_path: str = "dota2_map.jpg") -> bool:
        """
        Download a Dota 2 map image from the internet.
        
        Args:
            save_path: Where to save the downloaded image
            
        Returns:
            True if successful, False otherwise
        """
        # URL to a Dota 2 map image (you may need to find a better source)
        map_urls = [
            "https://liquipedia.net/commons/thumb/5/56/Dota_2_Map.jpg/800px-Dota_2_Map.jpg",
            "https://static.wikia.nocookie.net/dota2_gamepedia/images/1/14/Minimap_7.23.jpg"
        ]
        
        for url in map_urls:
            try:
                response = requests.get(url, timeout=10)
                response.raise_for_status()
                
                with open(save_path, 'wb') as f:
                    f.write(response.content)
                
                # Try to load the image to verify it's valid
                if self.load_map_image(save_path):
                    print(f"Map image downloaded and saved to {save_path}")
                    return True
                    
            except Exception as e:
                print(f"Failed to download from {url}: {e}")
                continue
        
        print("Failed to download map image from all sources")
        return False
    
    def normalize_coordinates(self, x: float, y: float) -> Tuple[float, float]:
        """
        Normalize Dota 2 coordinates to map image coordinates.
        
        Args:
            x, y: Dota 2 world coordinates
            
        Returns:
            Normalized coordinates for plotting
        """
        # Dota 2 coordinates range from approximately -8000 to 8000
        # Normalize to 0-1 range
        norm_x = (x + self.MAP_CENTER_X) / self.MAP_WIDTH
        norm_y = (y + self.MAP_CENTER_Y) / self.MAP_HEIGHT
        
        # Clamp to valid range
        norm_x = max(0, min(1, norm_x))
        norm_y = max(0, min(1, norm_y))
        
        return norm_x, norm_y
    
    def plot_wards_by_time(self, ward_events: List[Dict], match_data: Dict, 
                          time_threshold: int = 360, save_prefix: str = "wards") -> Tuple:
        """
        Plot ward placements split by time periods (pre and post threshold).
        
        Args:
            ward_events: List of ward placement events
            match_data: Match data containing team information
            time_threshold: Time threshold in seconds (default 6 minutes = 360 seconds)
            save_prefix: Prefix for saved filenames
            
        Returns:
            Tuple of (pre_figure, post_figure)
        """
        # Split wards by time
        pre_wards = [w for w in ward_events if w.get('time', 0) <= time_threshold]
        post_wards = [w for w in ward_events if w.get('time', 0) > time_threshold]
        
        # Get team names
        radiant_name = self._get_team_display_name(match_data, 'radiant')
        dire_name = self._get_team_display_name(match_data, 'dire')
        
        # Create pre-6min visualization
        pre_title = f"Early Game Wards (0-{time_threshold//60}min)\n{radiant_name} vs {dire_name}"
        pre_fig = self.plot_wards(pre_wards, title=pre_title, 
                                 save_path=f"{save_prefix}_pre6min.png", show_plot=False)
        
        # Create post-6min visualization
        post_title = f"Mid/Late Game Wards ({time_threshold//60}min+)\n{radiant_name} vs {dire_name}"
        post_fig = self.plot_wards(post_wards, title=post_title, 
                                  save_path=f"{save_prefix}_post6min.png", show_plot=False)
        
        return pre_fig, post_fig
    
    def _get_team_display_name(self, match_data: Dict, team: str) -> str:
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
    
    def plot_wards(self, ward_events: List[Dict], title: str = "Ward Placements", 
                   save_path: Optional[str] = None, show_plot: bool = True):
        """
        Plot ward placements on the map.
        
        Args:
            ward_events: List of ward placement events
            title: Plot title
            save_path: Path to save the plot (optional)
            show_plot: Whether to display the plot
            
        Returns:
            Matplotlib figure object
        """
        fig, ax = plt.subplots(1, 1, figsize=(12, 12))
        
        # Set up the plot
        if self.map_image:
            # Display the map image as background
            ax.imshow(self.map_image, extent=[0, 1, 0, 1], aspect='equal')
        else:
            # Create a simple grid background
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
            ax.set_facecolor('#2F4F2F')  # Dark green background
        
        # Plot each ward
        for event in ward_events:
            if event['x'] is None or event['y'] is None:
                continue
            
            # Normalize coordinates
            x, y = self.normalize_coordinates(event['x'], event['y'])
            
            # Get color based on ward type and team
            ward_type = event.get('type', 'observer')
            team = event.get('team', 'radiant')
            color = self.COLORS.get(ward_type, {}).get(team, '#FFFFFF')
            
            # Plot the ward
            marker = 'o' if ward_type == 'observer' else 's'  # Circle for observer, square for sentry
            size = 100 if ward_type == 'observer' else 80
            
            ax.scatter(x, y, c=color, marker=marker, s=size, 
                      edgecolors='black', linewidth=1, alpha=0.8,
                      label=f"{team.title()} {ward_type.title()}")
        
        # Remove duplicate labels
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc='upper right')
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Map X Coordinate')
        ax.set_ylabel('Map Y Coordinate')
        
        # Remove axis ticks for cleaner look
        ax.set_xticks([])
        ax.set_yticks([])
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        if show_plot:
            plt.show()
        
        return fig
    
    def create_heatmap(self, ward_events: List[Dict], grid_size: int = 50,
                      ward_type: Optional[str] = None, team: Optional[str] = None,
                      title: str = "Ward Placement Heatmap") -> plt.Figure:
        """
        Create a heatmap of ward placements.
        
        Args:
            ward_events: List of ward placement events
            grid_size: Size of the heatmap grid
            ward_type: Filter by ward type ('observer' or 'sentry')
            team: Filter by team ('radiant' or 'dire')
            title: Plot title
            
        Returns:
            Matplotlib figure object
        """
        # Filter events if needed
        filtered_events = ward_events
        if ward_type:
            filtered_events = [e for e in filtered_events if e.get('type') == ward_type]
        if team:
            filtered_events = [e for e in filtered_events if e.get('team') == team]
        
        # Create a grid for the heatmap
        heatmap = np.zeros((grid_size, grid_size))
        
        for event in filtered_events:
            if event['x'] is None or event['y'] is None:
                continue
            
            # Normalize coordinates to grid indices
            x, y = self.normalize_coordinates(event['x'], event['y'])
            grid_x = int(x * (grid_size - 1))
            grid_y = int(y * (grid_size - 1))
            
            # Increment the heatmap
            heatmap[grid_y, grid_x] += 1
        
        # Create the plot
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))
        
        # Plot heatmap
        im = ax.imshow(heatmap, cmap='hot', interpolation='bilinear', 
                      extent=[0, 1, 0, 1], origin='lower')
        
        # Add colorbar
        plt.colorbar(im, ax=ax, label='Number of Wards')
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Map X Coordinate')
        ax.set_ylabel('Map Y Coordinate')
        
        return fig
    
    def analyze_ward_patterns(self, ward_events: List[Dict]) -> Dict:
        """
        Analyze ward placement patterns and return statistics.
        
        Args:
            ward_events: List of ward placement events
            
        Returns:
            Dictionary containing analysis results
        """
        analysis = {
            'total_wards': len(ward_events),
            'by_type': {},
            'by_team': {},
            'by_time': {},
            'coordinates': []
        }
        
        for event in ward_events:
            # Count by type
            ward_type = event.get('type', 'unknown')
            analysis['by_type'][ward_type] = analysis['by_type'].get(ward_type, 0) + 1
            
            # Count by team
            team = event.get('team', 'unknown')
            analysis['by_team'][team] = analysis['by_team'].get(team, 0) + 1
            
            # Group by time periods (every 5 minutes)
            time_period = (event.get('time', 0) // 300) * 5  # 5-minute intervals
            analysis['by_time'][time_period] = analysis['by_time'].get(time_period, 0) + 1
            
            # Store coordinates for further analysis
            if event['x'] is not None and event['y'] is not None:
                analysis['coordinates'].append((event['x'], event['y']))
        
        return analysis

# Example usage
if __name__ == "__main__":
    # Create visualizer
    visualizer = DotaMapVisualizer()
    
    # Try to download a map image
    if not visualizer.download_map_image("dota2_map.jpg"):
        print("Using basic grid background instead of map image")
    
    # Example ward data (you would get this from the OpenDota API)
    example_wards = [
        {'type': 'observer', 'team': 'radiant', 'x': -2000, 'y': -2000, 'time': 300},
        {'type': 'observer', 'team': 'dire', 'x': 2000, 'y': 2000, 'time': 320},
        {'type': 'sentry', 'team': 'radiant', 'x': -1000, 'y': 1000, 'time': 600},
        {'type': 'sentry', 'team': 'dire', 'x': 1000, 'y': -1000, 'time': 620},
    ]
    
    # Create visualization
    fig = visualizer.plot_wards(example_wards, "Example Ward Placements", show_plot=False)
    
    # Analyze patterns
    analysis = visualizer.analyze_ward_patterns(example_wards)
    print("Ward Analysis:")
    print(f"Total wards: {analysis['total_wards']}")
    print(f"By type: {analysis['by_type']}")
    print(f"By team: {analysis['by_team']}")
    print(f"By time: {analysis['by_time']}")