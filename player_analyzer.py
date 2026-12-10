"""
Player-centric Dota 2 ward profiling and situational replay analysis.
Identifies a player's recurring ward spots across matches, game stages, and game situations.
"""

import os
import argparse
import json
from typing import List, Dict, Optional, Tuple, Any
import numpy as np

# Headless matplotlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from opendota_api import OpenDotaAPI
from map_visualizer import DotaMapVisualizer


class PlayerWardProfiler:
    """
    Profiles a player's warding habits across multiple replays.
    Identifies common spots, situational habits (ahead vs behind),
    and survival/deward rates.
    """

    def __init__(self, api: Optional[OpenDotaAPI] = None,
                 visualizer: Optional[DotaMapVisualizer] = None):
        """
        Initialize the PlayerWardProfiler.

        Args:
            api: Optional OpenDotaAPI client instance.
            visualizer: Optional DotaMapVisualizer instance.
        """
        self.api = api or OpenDotaAPI()
        self.visualizer = visualizer or DotaMapVisualizer()

    def fetch_player_wards(self, account_id: int, max_matches: int = 20) -> List[Dict]:
        """
        Fetch a player's recent matches, extract their placed wards, and enrich
        with situational context (game stage, net worth lead, side).

        Args:
            account_id: Steam32 account ID of the player.
            max_matches: Maximum number of matches to examine.

        Returns:
            List of enriched ward event dictionaries placed by this player.
        """
        matches = self.api.get_player_matches(account_id, limit=max_matches)
        if not matches:
            print(f"No match history found for account {account_id}")
            return []

        print(f"Retrieved {len(matches)} match summaries for player {account_id}. Processing parsed replays...")
        player_wards: List[Dict] = []
        parsed_count = 0

        for i, m in enumerate(matches, 1):
            mid = m.get('match_id')
            if not mid:
                continue

            match_data = self.api.get_match_data(mid)
            if not match_data:
                continue

            # Check if match was parsed
            is_parsed = 'radiant_gold_adv' in match_data or any('obs_log' in p for p in match_data.get('players', []))
            if not is_parsed:
                continue

            parsed_count += 1
            extracted = self.extract_player_wards_from_match(account_id, match_data)
            player_wards.extend(extracted)

        print(f"Processed {parsed_count} parsed replays. Found {len(player_wards)} total wards placed by player {account_id}.")
        return player_wards

    def extract_player_wards_from_match(self, account_id: int, match_data: Dict) -> List[Dict]:
        """
        Extract all wards placed by a specific player in a single match and enrich with
        situational context (gold lead, stage, team).

        Args:
            account_id: Player's Steam32 account ID.
            match_data: Complete OpenDota match dictionary.

        Returns:
            List of enriched ward event dictionaries.
        """
        match_id = match_data.get('match_id')
        gold_adv = match_data.get('radiant_gold_adv', [])
        radiant_win = match_data.get('radiant_win', False)

        # Identify player's slot and team
        player_info = None
        for p in match_data.get('players', []):
            if p.get('account_id') == account_id:
                player_info = p
                break

        if not player_info:
            return []

        slot = player_info.get('player_slot', 0)
        is_rad = player_info.get('isRadiant')
        if is_rad is None:
            is_rad = (slot & 128) == 0
        player_team = 'radiant' if is_rad else 'dire'
        hero_id = player_info.get('hero_id')
        player_won = (player_team == 'radiant' and radiant_win) or (player_team == 'dire' and not radiant_win)

        # Extract all match wards
        all_match_wards = self.api.extract_ward_data(match_data)

        # Filter strictly to this player
        player_wards = []
        for w in all_match_wards:
            if w.get('player_slot') == slot or w.get('account_id') == account_id:
                w_copy = dict(w)
                t = w.get('time', 0)

                # 1. Game stage
                if t <= 600:
                    stage = 'laning'
                elif t <= 1500:
                    stage = 'mid_game'
                else:
                    stage = 'late_game'
                w_copy['stage'] = stage

                # 2. Team net worth advantage at ward placement minute
                # gold_adv list is 1 entry per minute (index 0 is min 0)
                minute = max(0, int(t // 60))
                rad_lead = 0
                if gold_adv:
                    if minute < len(gold_adv):
                        rad_lead = gold_adv[minute]
                    else:
                        rad_lead = gold_adv[-1]

                team_lead = rad_lead if is_rad else -rad_lead
                w_copy['gold_lead'] = team_lead

                if team_lead > 2500:
                    state = 'ahead'
                elif team_lead < -2500:
                    state = 'behind'
                else:
                    state = 'even'
                w_copy['state'] = state

                w_copy['hero_id'] = hero_id
                w_copy['hero_name'] = self.api.get_hero_name(hero_id) if hero_id else None
                w_copy['won_match'] = player_won
                player_wards.append(w_copy)

        return player_wards

    def cluster_ward_spots(self, ward_events: List[Dict],
                           distance_threshold: float = 3.5) -> List[Dict]:
        """
        Group nearby ward placements into recurring spatial spots using agglomerative clustering.

        Args:
            ward_events: List of ward event dictionaries with 'x' and 'y'.
            distance_threshold: Maximum distance in cell units (~450 Hammer units)
                               to be considered the same strategic spot.

        Returns:
            List of cluster summary dictionaries sorted by ward frequency (descending).
        """
        valid_wards = [w for w in ward_events if w.get('x') is not None and w.get('y') is not None]
        if not valid_wards:
            return []

        coords = np.array([[w['x'], w['y']] for w in valid_wards], dtype=np.float32)

        if len(coords) == 1:
            labels = np.array([1])
        else:
            try:
                from scipy.spatial.distance import pdist
                from scipy.cluster.hierarchy import linkage, fcluster
                dists = pdist(coords)
                z = linkage(dists, method='complete')
                labels = fcluster(z, t=distance_threshold, criterion='distance')
            except Exception:
                # Fallback simple grid binning if clustering library fails
                grid_keys = [f"{int(w['x']//3.5)}_{int(w['y']//3.5)}" for w in valid_wards]
                unique_keys = {k: i + 1 for i, k in enumerate(set(grid_keys))}
                labels = np.array([unique_keys[k] for k in grid_keys])

        clusters = []
        for cluster_id in np.unique(labels):
            indices = np.where(labels == cluster_id)[0]
            cluster_wards = [valid_wards[idx] for idx in indices]
            pts = coords[indices]
            cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))

            # Aggregate cluster statistics
            obs_count = sum(1 for w in cluster_wards if w.get('type') == 'observer')
            sen_count = sum(1 for w in cluster_wards if w.get('type') == 'sentry')
            dewarded_count = sum(1 for w in cluster_wards if w.get('dewarded'))

            obs_lifespans = [w['lifespan'] for w in cluster_wards if w.get('type') == 'observer' and w.get('lifespan') is not None]
            avg_lifespan = round(float(np.mean(obs_lifespans)), 1) if obs_lifespans else None

            stages = {'laning': 0, 'mid_game': 0, 'late_game': 0}
            for w in cluster_wards:
                st = w.get('stage', 'mid_game')
                stages[st] = stages.get(st, 0) + 1

            states = {'ahead': 0, 'behind': 0, 'even': 0}
            for w in cluster_wards:
                st = w.get('state', 'even')
                states[st] = states.get(st, 0) + 1

            sides = {'radiant': 0, 'dire': 0}
            for w in cluster_wards:
                sd = w.get('team', 'radiant')
                sides[sd] = sides.get(sd, 0) + 1

            clusters.append({
                'cluster_id': int(cluster_id),
                'centroid_x': cx,
                'centroid_y': cy,
                'total_count': len(cluster_wards),
                'observer_count': obs_count,
                'sentry_count': sen_count,
                'dewarded_count': dewarded_count,
                'deward_rate': round(dewarded_count / len(cluster_wards), 3),
                'avg_obs_lifespan': avg_lifespan,
                'stages': stages,
                'states': states,
                'sides': sides,
                'wards': cluster_wards
            })

        # Sort by most frequent spots first
        clusters.sort(key=lambda c: c['total_count'], reverse=True)
        return clusters

    def plot_top_spots(self, ward_events: List[Dict],
                       clusters: List[Dict],
                       top_n: int = 10,
                       title: str = "Player Most Frequent Ward Spots",
                       save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot the player's top recurring ward spots with centroid badges and frequency labels.

        Args:
            ward_events: List of all individual ward events.
            clusters: List of clustered spots.
            top_n: Number of top spots to highlight.
            title: Plot title.
            save_path: File path to save image.

        Returns:
            Matplotlib Figure object.
        """
        fig, ax = plt.subplots(1, 1, figsize=(12, 12), dpi=160)

        if self.visualizer.map_image:
            ax.imshow(self.visualizer.map_image, extent=[0, 1, 0, 1], aspect='equal')
        else:
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_facecolor('#1e293b')

        # 1. Plot individual wards in background with low alpha
        for w in ward_events:
            nx, ny = self.visualizer.normalize_coordinates(w['x'], w['y'])
            ax.scatter(nx, ny, c='#94a3b8', alpha=0.35, s=25, zorder=2)

        # 2. Highlight top clusters
        top_clusters = clusters[:top_n]
        for rank, c in enumerate(top_clusters, 1):
            cx, cy = self.visualizer.normalize_coordinates(c['centroid_x'], c['centroid_y'])
            cnt = c['total_count']
            dew_rate = c['deward_rate']

            # High deward rate (>40%) spots highlighted in amber/red, safe spots in green/cyan
            color = '#ef4444' if dew_rate > 0.40 else '#10b981'

            badge_size = min(400 + cnt * 70, 1100)
            ax.scatter(cx, cy, s=badge_size, c=color, alpha=0.85, edgecolors='#ffffff',
                       linewidth=2.0, zorder=4)

            # Rank number inside circle
            ax.text(cx, cy, f"#{rank}\n({cnt}x)", color='#ffffff', fontsize=8,
                    fontweight='bold', ha='center', va='center', zorder=5)

        ax.set_title(title, fontsize=15, fontweight='bold', pad=12)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=200, bbox_inches='tight')
            print(f"Top spots visualization saved to {save_path}")

        return fig

    def plot_situational_comparison(self, ward_events: List[Dict],
                                   title_prefix: str = "Player Wards",
                                   save_path: Optional[str] = None) -> plt.Figure:
        """
        Create a 2-panel comparison showing warding when Ahead vs. when Behind.

        Args:
            ward_events: Enriched ward events with 'state' ('ahead' | 'behind').
            title_prefix: Title prefix for figure.
            save_path: File path to save image.

        Returns:
            Matplotlib Figure object.
        """
        ahead_wards = [w for w in ward_events if w.get('state') == 'ahead']
        behind_wards = [w for w in ward_events if w.get('state') == 'behind']

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 9), dpi=150)

        for ax, subset, subtitle, color in [
            (ax1, ahead_wards, f"When Ahead (> +2.5k gold lead)\n{len(ahead_wards)} wards", '#10b981'),
            (ax2, behind_wards, f"When Behind (< -2.5k gold deficit)\n{len(behind_wards)} wards", '#ef4444')
        ]:
            if self.visualizer.map_image:
                ax.imshow(self.visualizer.map_image, extent=[0, 1, 0, 1], aspect='equal')
            else:
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_facecolor('#1e293b')

            for w in subset:
                nx, ny = self.visualizer.normalize_coordinates(w['x'], w['y'])
                marker = 'o' if w.get('type') == 'observer' else 's'
                ax.scatter(nx, ny, c=color, marker=marker, s=80, alpha=0.85,
                           edgecolors='black', linewidth=1.2, zorder=3)

            ax.set_title(subtitle, fontsize=13, fontweight='bold', pad=10)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)

        fig.suptitle(f"{title_prefix} - Situational Comparison", fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=200, bbox_inches='tight')
            print(f"Situational comparison saved to {save_path}")

        return fig

    def save_player_dossier(self, account_id: int, ward_events: List[Dict],
                            clusters: List[Dict], output_file: str):
        """
        Write a comprehensive scouting report text file for a player.
        """
        total = len(ward_events)
        obs_total = sum(1 for w in ward_events if w.get('type') == 'observer')
        sen_total = sum(1 for w in ward_events if w.get('type') == 'sentry')
        dew_total = sum(1 for w in ward_events if w.get('dewarded'))
        dew_rate = (dew_total / total * 100) if total else 0.0

        obs_lifespans = [w['lifespan'] for w in ward_events if w.get('type') == 'observer' and w.get('lifespan') is not None]
        avg_life = f"{np.mean(obs_lifespans):.1f}s" if obs_lifespans else "N/A"

        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(f"==========================================================\n")
                f.write(f"           PLAYER WARD PROFILING DOSSIER\n")
                f.write(f"           Account ID: {account_id}\n")
                f.write(f"==========================================================\n\n")

                f.write(f"SUMMARY STATISTICS:\n")
                f.write(f"  Total Wards Tracked:     {total}\n")
                f.write(f"  Observer Wards:          {obs_total}\n")
                f.write(f"  Sentry Wards:            {sen_total}\n")
                f.write(f"  Overall Dewarded Rate:   {dew_rate:.1f}% ({dew_total}/{total})\n")
                f.write(f"  Avg Observer Lifespan:   {avg_life} (Max: 360s)\n\n")

                hero_counts = {}
                for w in ward_events:
                    h_name = w.get('hero_name') or (self.api.get_hero_name(w.get('hero_id')) if w.get('hero_id') else None)
                    if h_name:
                        hero_counts[h_name] = hero_counts.get(h_name, 0) + 1

                if hero_counts:
                    f.write("HEROES PLAYED (Wards Placed):\n")
                    for h_name, cnt in sorted(hero_counts.items(), key=lambda x: x[1], reverse=True):
                        pct = (cnt / total * 100) if total else 0
                        f.write(f"  {h_name:20s}: {cnt:3d} wards ({pct:.1f}%)\n")
                    f.write("\n")

                f.write(f"GAME STAGE BREAKDOWN:\n")
                for stage in ['laning', 'mid_game', 'late_game']:
                    cnt = sum(1 for w in ward_events if w.get('stage') == stage)
                    pct = (cnt / total * 100) if total else 0
                    f.write(f"  {stage.replace('_', ' ').title():12s}: {cnt:3d} wards ({pct:.1f}%)\n")
                f.write("\n")

                f.write(f"SITUATIONAL PREFERENCES (Ahead vs Behind):\n")
                for state in ['ahead', 'behind', 'even']:
                    cnt = sum(1 for w in ward_events if w.get('state') == state)
                    pct = (cnt / total * 100) if total else 0
                    f.write(f"  Playing {state.title():6s}: {cnt:3d} wards ({pct:.1f}%)\n")
                f.write("\n")

                f.write(f"TOP RECURRING WARD SPOTS (Clustered by ~450 unit radius):\n")
                f.write(f"Rank | Centroid (X, Y) | Placements | Obs / Sen | Deward Rate | Avg Life | Dominant Stage\n")
                f.write("-" * 88 + "\n")

                for rank, c in enumerate(clusters[:10], 1):
                    cx, cy = c['centroid_x'], c['centroid_y']
                    cnt = c['total_count']
                    obs = c['observer_count']
                    sen = c['sentry_count']
                    dr = f"{c['deward_rate']*100:.0f}%"
                    life = f"{c['avg_obs_lifespan']:.0f}s" if c['avg_obs_lifespan'] else "-"
                    top_st = max(c['stages'].items(), key=lambda x: x[1])[0]

                    f.write(f" #{rank:2d} | ({cx:5.1f}, {cy:5.1f}) |    {cnt:3d}     |   {obs:2d}/{sen:2d}   |    {dr:5s}    |   {life:4s}   | {top_st}\n")

                f.write("\n==========================================================\n")
            print(f"Player dossier saved to {output_file}")
        except Exception as e:
            print(f"Warning: Failed to save dossier {output_file}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Dota 2 Player Ward Profiler")
    parser.add_argument("--player", type=int, required=True, help="Steam32 account ID of player to analyze")
    parser.add_argument("--matches", type=int, default=15, help="Number of recent matches to fetch")
    parser.add_argument("--output-dir", type=str, default="results",
                        help="Base directory for results (default: results)")

    args = parser.parse_args()

    profiler = PlayerWardProfiler()
    print(f"=== Profiling Player {args.player} ===")

    wards = profiler.fetch_player_wards(args.player, max_matches=args.matches)
    if not wards:
        print(f"No wards found for player {args.player}.")
        return

    clusters = profiler.cluster_ward_spots(wards)

    player_dir = os.path.join(args.output_dir, f"player_{args.player}")
    os.makedirs(player_dir, exist_ok=True)

    profiler.plot_top_spots(wards, clusters, top_n=8,
                            save_path=os.path.join(player_dir, "top_spots.png"))
    profiler.plot_situational_comparison(wards,
                                         save_path=os.path.join(player_dir, "situations.png"))

    # Opening observer wards (placed before 90s, opening game)
    opening_obs = [w for w in wards if w.get('type') == 'observer' and w.get('time', 999) <= 90]
    if opening_obs:
        profiler.visualizer.plot_wards(
            opening_obs,
            title=f"Player {args.player} - Opening Observer Wards (Pre-Min 1)",
            save_path=os.path.join(player_dir, "starting_wards.png"),
            show_dewards=True,
            show_plot=False
        )

    profiler.save_player_dossier(args.player, wards, clusters,
                                 os.path.join(player_dir, "dossier.txt"))

    print(f"\n✓ Player profiling completed! Outputs saved to {player_dir}/:")
    print(f"  - top_spots.png (Recurring spot map)")
    print(f"  - situations.png (Ahead vs Behind comparison)")
    if opening_obs:
        print(f"  - starting_wards.png (Opening observer wards before min 1)")
    print(f"  - dossier.txt (Scouting report)")


if __name__ == "__main__":
    main()
