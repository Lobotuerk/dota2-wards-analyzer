"""
Dota 2 map visualization tools for ward placements and heatmaps.
"""

import os
from typing import List, Dict, Tuple, Optional, Union
import numpy as np
from PIL import Image

# Use headless Agg backend to avoid crashes on systems without display servers
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class DotaMapVisualizer:
    """
    Visualizer for plotting Dota 2 ward placements and heatmaps onto the Dota 2 minimap.
    Correctly translates OpenDota Source 2 cell coordinates to minimap image space.
    """

    # Valve Source 2 dota_minimap_boundary:
    # Patch 7.33+ / 7.42 expanded map: [-9472, +9472] world units (span: 18944)
    # In OpenDota cell coordinates: cell = 128.0 + (world / 128.0) -> [54.0, 202.0] (span: 148.0)
    EXPANDED_BOUNDS = (54.0, 202.0, 54.0, 202.0)
    # Legacy pre-7.33 standard map: [-8192, +8192] -> [64.0, 192.0] (span: 128.0)
    LEGACY_BOUNDS = (64.0, 192.0, 64.0, 192.0)

    COLORS = {
        'observer': {
            'radiant': '#00FF00',  # Bright Green
            'dire': '#FF3333'      # Bright Red
        },
        'sentry': {
            'radiant': '#00E5FF',  # Bright Cyan
            'dire': '#E040FB'      # Bright Magenta
        }
    }

    def __init__(self, map_image_path: Optional[str] = "map.png",
                 bound_mode: str = "expanded",
                 custom_bounds: Optional[Tuple[float, float, float, float]] = None):
        """
        Initialize the DotaMapVisualizer.

        Args:
            map_image_path: Path to the Dota 2 map image file.
            bound_mode: 'expanded' (54..202 for 7.33+/7.42) or 'legacy' (64..192).
            custom_bounds: Optional tuple (min_x, max_x, min_y, max_y).
        """
        self.map_image_path = map_image_path
        self.map_image = None

        if custom_bounds:
            self.min_x, self.max_x, self.min_y, self.max_y = custom_bounds
        elif bound_mode == "legacy":
            self.min_x, self.max_x, self.min_y, self.max_y = self.LEGACY_BOUNDS
        else:
            self.min_x, self.max_x, self.min_y, self.max_y = self.EXPANDED_BOUNDS

        if map_image_path and os.path.isfile(map_image_path):
            self.load_map_image(map_image_path)

    def load_map_image(self, image_path: str) -> bool:
        """
        Load the Dota 2 map image from disk.
        """
        try:
            self.map_image = Image.open(image_path)
            self.map_image_path = image_path
            return True
        except Exception as e:
            print(f"Error loading map image {image_path}: {e}")
            return False

    def normalize_coordinates(self, x: float, y: float, clamp: bool = True,
                              coord_system: str = "auto") -> Tuple[float, float]:
        """
        Normalize OpenDota coordinates to [0.0, 1.0] image space.

        Dota 2 map geometry:
        - X increases from West (Radiant base ~64) to East (Dire base ~192).
        - Y increases from South (Radiant base ~64) to North (Dire base ~192).
        - (128, 128) is map center (River).

        In matplotlib data coordinates with extent=[0, 1, 0, 1]:
        - x=0, y=0 is bottom-left (Radiant).
        - x=1, y=1 is top-right (Dire).

        Args:
            x, y: Coordinate values (cell units or Hammer world units).
            clamp: Whether to clamp output to [0, 1].
            coord_system: 'auto', 'cell', or 'world' (Hammer units -8192..8192).

        Returns:
            (norm_x, norm_y) in [0.0, 1.0] range.
        """
        # If coordinates are in legacy Hammer world units (-8192..8192), convert to cell units
        is_world = coord_system == "world" or (
            coord_system == "auto" and (x < 0 or y < 0 or abs(x) > 256 or abs(y) > 256)
        )
        if is_world:
            x = 128.0 + (x / 128.0)
            y = 128.0 + (y / 128.0)

        span_x = self.max_x - self.min_x
        span_y = self.max_y - self.min_y

        norm_x = (x - self.min_x) / span_x
        norm_y = (y - self.min_y) / span_y

        if clamp:
            norm_x = max(0.0, min(1.0, norm_x))
            norm_y = max(0.0, min(1.0, norm_y))

        return float(norm_x), float(norm_y)

    def plot_wards(self, ward_events: List[Dict],
                   title: str = "Ward Placements",
                   save_path: Optional[str] = None,
                   show_plot: bool = False,
                   show_dewards: bool = True,
                   team: Optional[str] = None,
                   ward_type: Optional[str] = None) -> plt.Figure:
        """
        Plot ward placements on top of the Dota 2 minimap.

        Args:
            ward_events: List of ward event dictionaries.
            title: Title for the plot.
            save_path: Optional file path to save the generated image.
            show_plot: Whether to display interactive plot window.
            show_dewards: If True, indicates wards that were killed early with an 'x' mark.
            team: Filter by 'radiant' or 'dire'.
            ward_type: Filter by 'observer' or 'sentry'.

        Returns:
            Matplotlib Figure object.
        """
        filtered = ward_events
        if team:
            filtered = [w for w in filtered if w.get('team') == team]
        if ward_type:
            filtered = [w for w in filtered if w.get('type') == ward_type]

        fig, ax = plt.subplots(1, 1, figsize=(11, 11), dpi=150)

        if self.map_image:
            ax.imshow(self.map_image, extent=[0, 1, 0, 1], aspect='equal')
        else:
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_facecolor('#1e293b')
            ax.grid(True, color='#475569', alpha=0.3)

        plotted_labels = set()

        for ward in filtered:
            x_raw = ward.get('x')
            y_raw = ward.get('y')
            if x_raw is None or y_raw is None:
                continue

            nx, ny = self.normalize_coordinates(x_raw, y_raw)
            w_type = ward.get('type', 'observer')
            w_team = ward.get('team', 'radiant')
            dewarded = ward.get('dewarded', False)

            color = self.COLORS.get(w_type, {}).get(w_team, '#FFFFFF')
            marker = 'o' if w_type == 'observer' else 's'
            size = 110 if w_type == 'observer' else 90

            label_name = f"{w_team.title()} {w_type.title()}"
            label = label_name if label_name not in plotted_labels else None
            if label:
                plotted_labels.add(label_name)

            ax.scatter(nx, ny, c=color, marker=marker, s=size,
                       edgecolors='black', linewidth=1.5, alpha=0.9,
                       label=label, zorder=3)

            # Highlight early dewarded wards
            if show_dewards and dewarded:
                ax.scatter(nx, ny, marker='x', c='#000000', s=size * 0.45,
                           linewidth=2.0, zorder=4)

        # Build legend
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, loc='upper right', framealpha=0.85, facecolor='#0f172a',
                      edgecolor='#334155', labelcolor='#f8fafc', fontsize=10)

        ax.set_title(title, fontsize=15, fontweight='bold', pad=12)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=200, bbox_inches='tight')
            print(f"Plot saved to {save_path}")

        if show_plot:
            plt.show()

        return fig

    def create_heatmap(self, ward_events: List[Dict],
                       grid_size: int = 64,
                       ward_type: Optional[str] = None,
                       team: Optional[str] = None,
                       title: str = "Ward Placement Heatmap",
                       save_path: Optional[str] = None,
                       show_map: bool = True,
                       alpha: float = 0.6) -> plt.Figure:
        """
        Generate a spatial density heatmap of ward placements overlaid on the map.

        Args:
            ward_events: List of ward event dictionaries.
            grid_size: Resolution of 2D density grid.
            ward_type: Filter by 'observer' or 'sentry'.
            team: Filter by 'radiant' or 'dire'.
            title: Plot title.
            save_path: File path to save output image.
            show_map: Whether to render the map image underneath the heatmap.
            alpha: Transparency of heatmap layer.

        Returns:
            Matplotlib Figure object.
        """
        filtered = ward_events
        if ward_type:
            filtered = [w for w in filtered if w.get('type') == ward_type]
        if team:
            filtered = [w for w in filtered if w.get('team') == team]

        heatmap = np.zeros((grid_size, grid_size), dtype=np.float32)

        for w in filtered:
            x_raw, y_raw = w.get('x'), w.get('y')
            if x_raw is None or y_raw is None:
                continue

            nx, ny = self.normalize_coordinates(x_raw, y_raw)
            gx = int(nx * (grid_size - 1))
            gy = int(ny * (grid_size - 1))
            heatmap[gy, gx] += 1.0

        # Optional Gaussian smoothing for visual density
        try:
            from scipy.ndimage import gaussian_filter
            heatmap = gaussian_filter(heatmap, sigma=1.2)
        except ImportError:
            pass

        fig, ax = plt.subplots(1, 1, figsize=(11, 11), dpi=150)

        if show_map and self.map_image:
            ax.imshow(self.map_image, extent=[0, 1, 0, 1], aspect='equal')

        # Mask 0 values so map shows through unwarded areas
        masked_heatmap = np.ma.masked_where(heatmap < 0.05, heatmap)
        im = ax.imshow(masked_heatmap, cmap='plasma', interpolation='bilinear',
                       extent=[0, 1, 0, 1], origin='lower', alpha=alpha, zorder=2)

        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Ward Density', rotation=270, labelpad=15)

        ax.set_title(title, fontsize=15, fontweight='bold', pad=12)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=200, bbox_inches='tight')
            print(f"Heatmap saved to {save_path}")

        return fig

    def plot_starting_wards(self, ward_events: List[Dict],
                            match_data: Optional[Dict] = None,
                            save_path: Optional[str] = None,
                            max_per_team: int = 2) -> plt.Figure:
        """
        Plot the starting observer wards (the first 2 observers placed by each team).
        These opening wards are typically placed before minute 1 during the opening strategy phase.

        Args:
            ward_events: List of ward event dictionaries.
            match_data: Optional match data containing team tags/names.
            save_path: Optional file path to save plot image.
            max_per_team: Maximum starting observer wards to include per team (default: 2).

        Returns:
            Matplotlib Figure object.
        """
        obs = [w for w in ward_events if w.get('type') == 'observer' and w.get('x') is not None and w.get('y') is not None]
        obs.sort(key=lambda w: w.get('time', 0))

        rad_obs = [w for w in obs if w.get('team') == 'radiant'][:max_per_team]
        dire_obs = [w for w in obs if w.get('team') == 'dire'][:max_per_team]
        starting = rad_obs + dire_obs

        fig, ax = plt.subplots(1, 1, figsize=(11, 11), dpi=150)

        if self.map_image:
            ax.imshow(self.map_image, extent=[0, 1, 0, 1], aspect='equal')
        else:
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_facecolor('#1e293b')

        for w in starting:
            nx, ny = self.normalize_coordinates(w['x'], w['y'])
            team = w.get('team', 'radiant')
            color = self.COLORS['observer'][team]

            # High-visibility marker
            ax.scatter(nx, ny, c=color, s=240, edgecolors='#ffffff', linewidth=2.5, zorder=5)

            # Dewarded indicator
            if w.get('dewarded'):
                ax.scatter(nx, ny, marker='x', c='#000000', s=90, linewidth=2.2, zorder=6)

            # Label text: Team Hero (time)
            t = w.get('time', 0)
            sign = '-' if t < 0 else '+'
            m, s = divmod(abs(t), 60)
            time_str = f"{sign}{m}:{s:02d}"
            hero = w.get('hero_name') or f"Slot {w.get('player_slot')}"

            label = f"{team.title()} {hero}\n({time_str})"
            if w.get('dewarded'):
                label += " [Dewarded]"

            ox = -14 if nx > 0.5 else 14
            oy = -14 if ny > 0.5 else 14
            ha = 'right' if nx > 0.5 else 'left'
            va = 'top' if ny > 0.5 else 'bottom'

            ax.annotate(
                label, (nx, ny),
                xytext=(ox, oy), textcoords='offset points',
                fontsize=9, fontweight='bold', color='#ffffff', ha=ha, va=va,
                bbox=dict(boxstyle='round,pad=0.35', facecolor='#0f172a', edgecolor=color, alpha=0.9, lw=1.5),
                arrowprops=dict(arrowstyle='->', color='#ffffff', lw=1.2),
                zorder=7
            )

        title = "Opening Observer Wards (First 2 Obs per Team)"
        if match_data:
            r_name = match_data.get('radiant_team_name', 'Radiant')
            d_name = match_data.get('dire_team_name', 'Dire')
            title += f"\n{r_name} vs {d_name}"

        ax.set_title(title, fontsize=15, fontweight='bold', pad=14)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=200, bbox_inches='tight')
            print(f"Starting wards plot saved to {save_path}")

        return fig

    def plot_wards_by_stage(self, ward_events: List[Dict],
                            match_data: Optional[Dict] = None,
                            save_prefix: str = "wards") -> Dict[str, plt.Figure]:
        """
        Plot ward placements segmented into strategic Dota 2 game phases:
        1. Laning Stage (0 - 10 min)
        2. Mid Game (10 - 25 min)
        3. Late Game (25+ min)

        Args:
            ward_events: List of ward event dictionaries.
            match_data: Optional match data containing team tags/names.
            save_prefix: Output filename prefix.

        Returns:
            Dictionary mapping stage name to Figure object.
        """
        stages = {
            'laning': [w for w in ward_events if w.get('time', 0) <= 600],
            'mid_game': [w for w in ward_events if 600 < w.get('time', 0) <= 1500],
            'late_game': [w for w in ward_events if w.get('time', 0) > 1500]
        }

        titles = {
            'laning': "Laning Phase Wards (0-10 min)",
            'mid_game': "Mid Game Wards (10-25 min)",
            'late_game': "Late Game Wards (25+ min)"
        }

        figures = {}
        for stage_name, stage_wards in stages.items():
            if not stage_wards:
                continue
            title = titles[stage_name]
            if match_data:
                r_name = match_data.get('radiant_team_name', 'Radiant')
                d_name = match_data.get('dire_team_name', 'Dire')
                title += f"\n{r_name} vs {d_name}"

            path = f"{save_prefix}_{stage_name}.png"
            fig = self.plot_wards(stage_wards, title=title, save_path=path, show_plot=False)
            figures[stage_name] = fig

        return figures

    def plot_wards_by_time(self, ward_events: List[Dict], match_data: Dict,
                          time_threshold: int = 360, save_prefix: str = "wards") -> Tuple:
        """
        Backwards-compatible method to split wards at a single threshold (e.g. 6 min).
        """
        pre_wards = [w for w in ward_events if w.get('time', 0) <= time_threshold]
        post_wards = [w for w in ward_events if w.get('time', 0) > time_threshold]

        pre_title = f"Early Game Wards (0-{time_threshold//60}min)"
        pre_fig = self.plot_wards(pre_wards, title=pre_title,
                                 save_path=f"{save_prefix}_pre6min.png", show_plot=False)

        post_title = f"Mid/Late Game Wards ({time_threshold//60}min+)"
        post_fig = self.plot_wards(post_wards, title=post_title,
                                  save_path=f"{save_prefix}_post6min.png", show_plot=False)

        return pre_fig, post_fig

    def analyze_ward_patterns(self, ward_events: List[Dict]) -> Dict:
        """
        Compute comprehensive ward placement statistics including dewarding and lifespans.

        Args:
            ward_events: List of ward placement events.

        Returns:
            Dictionary containing aggregated analysis results.
        """
        analysis = {
            'total_wards': len(ward_events),
            'by_type': {},
            'by_team': {},
            'by_stage': {'laning': 0, 'mid_game': 0, 'late_game': 0},
            'by_time': {},
            'dewarded_count': 0,
            'deward_rate': 0.0,
            'avg_obs_lifespan': 0.0,
            'coordinates': []
        }

        obs_lifespans = []

        for event in ward_events:
            w_type = event.get('type', 'unknown')
            analysis['by_type'][w_type] = analysis['by_type'].get(w_type, 0) + 1

            team = event.get('team', 'unknown')
            analysis['by_team'][team] = analysis['by_team'].get(team, 0) + 1

            t = event.get('time', 0)
            if t <= 600:
                analysis['by_stage']['laning'] += 1
            elif t <= 1500:
                analysis['by_stage']['mid_game'] += 1
            else:
                analysis['by_stage']['late_game'] += 1

            # 5-minute intervals
            interval = max(0, (t // 300) * 5)
            analysis['by_time'][interval] = analysis['by_time'].get(interval, 0) + 1

            if event.get('dewarded'):
                analysis['dewarded_count'] += 1

            if w_type == 'observer' and event.get('lifespan') is not None:
                obs_lifespans.append(event['lifespan'])

            if event.get('x') is not None and event.get('y') is not None:
                analysis['coordinates'].append((event['x'], event['y']))

        if ward_events:
            analysis['deward_rate'] = round(analysis['dewarded_count'] / len(ward_events), 3)

        if obs_lifespans:
            analysis['avg_obs_lifespan'] = round(float(np.mean(obs_lifespans)), 1)

        return analysis
