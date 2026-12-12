"""
Territory and vision modeling for Dota 2.
Calculates allied vision/control area and defines the opposite team's area
as the negative (complement) of the allied team's territory.
"""

from typing import Dict, List, Tuple, Optional
import numpy as np


class DotaTerritoryModel:
    """
    Computes spatial territory masks and vision boundaries on the Dota 2 grid.
    Opposite team territory is defined as the negative (1.0 - allied_vision)
    of the allied team's control area.
    """

    # Valve Source 2 cell bounds for Patch 7.33+ / 7.42
    MIN_CELL = 54.0
    MAX_CELL = 202.0
    CELL_SPAN = 148.0

    # Static positions of towers and fountains in cell coordinates
    # (Derived from Hammer world coordinates: cell = 128.0 + world / 128.0)
    BUILDINGS = {
        'radiant': {
            'fountain': (69.8, 74.1),
            'ancient': (82.2, 86.4),
            'npc_dota_goodguys_tower1_top': (79.3, 142.1),
            'npc_dota_goodguys_tower2_top': (80.0, 121.5),
            'npc_dota_goodguys_tower3_top': (76.4, 101.6),
            'npc_dota_goodguys_tower1_mid': (115.7, 117.0),
            'npc_dota_goodguys_tower2_mid': (100.0, 105.4),
            'npc_dota_goodguys_tower3_mid': (92.1, 95.6),
            'npc_dota_goodguys_tower1_bot': (166.5, 80.1),
            'npc_dota_goodguys_tower2_bot': (121.6, 79.0),
            'npc_dota_goodguys_tower3_bot': (97.0, 80.3),
            'npc_dota_goodguys_tower4_top': (85.9, 87.3),
            'npc_dota_goodguys_tower4_bot': (86.9, 86.2),
        },
        'dire': {
            'fountain': (186.2, 181.9),
            'ancient': (171.0, 167.1),
            'npc_dota_badguys_tower1_top': (91.2, 175.0),
            'npc_dota_badguys_tower2_top': (128.0, 175.0),
            'npc_dota_badguys_tower3_top': (155.6, 173.2),
            'npc_dota_badguys_tower1_mid': (136.2, 131.7),
            'npc_dota_badguys_tower2_mid': (147.5, 144.4),
            'npc_dota_badguys_tower3_mid': (161.6, 157.5),
            'npc_dota_badguys_tower1_bot': (177.2, 115.0),
            'npc_dota_badguys_tower2_bot': (177.8, 132.4),
            'npc_dota_badguys_tower3_bot': (177.4, 151.6),
            'npc_dota_badguys_tower4_top': (166.5, 165.3),
            'npc_dota_badguys_tower4_bot': (167.7, 164.0),
        }
    }

    # Vision & influence radii in cell units (1 cell = 128 Hammer world units)
    # Observer vision = 1600 units -> 12.5 cells
    # Sentry True Sight = 1000 units -> 7.8 cells
    # Tower vision/control = 1600 units -> 12.5 cells
    # Base/Fountain control = 2500 units -> 19.5 cells
    RADII = {
        'observer': 12.5,
        'sentry': 8.0,
        'tower': 12.5,
        'fountain': 20.0,
        'ancient': 14.0,
        'hero': 10.0
    }

    def __init__(self, grid_size: int = 64):
        """
        Initialize the territory model with a discrete spatial grid.

        Args:
            grid_size: Resolution of the spatial grid (default: 64x64).
        """
        self.grid_size = grid_size
        self.cell_step = self.CELL_SPAN / float(grid_size)

        # Precompute coordinate grids in cell units
        lin = np.linspace(self.MIN_CELL + self.cell_step / 2.0,
                          self.MAX_CELL - self.cell_step / 2.0,
                          grid_size)
        self.grid_x, self.grid_y = np.meshgrid(lin, lin)

    def cell_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Convert cell coordinates to grid indices (col, row)."""
        gx = int((x - self.MIN_CELL) / self.CELL_SPAN * (self.grid_size - 1))
        gy = int((y - self.MIN_CELL) / self.CELL_SPAN * (self.grid_size - 1))
        gx = max(0, min(self.grid_size - 1, gx))
        gy = max(0, min(self.grid_size - 1, gy))
        return gx, gy

    def grid_to_cell(self, gx: int, gy: int) -> Tuple[float, float]:
        """Convert grid indices (col, row) to cell coordinates."""
        cx = self.MIN_CELL + (gx / float(self.grid_size - 1)) * self.CELL_SPAN
        cy = self.MIN_CELL + (gy / float(self.grid_size - 1)) * self.CELL_SPAN
        return cx, cy

    def get_alive_towers(self, match_data: Dict, time_seconds: int, team: str) -> Dict[str, Tuple[float, float]]:
        """
        Determine which towers of a team were still standing at time_seconds.
        """
        prefix = 'npc_dota_goodguys_' if team == 'radiant' else 'npc_dota_badguys_'
        alive = {}

        # Start with all towers
        for b_name, coords in self.BUILDINGS[team].items():
            if b_name in ['fountain', 'ancient'] or b_name.startswith(prefix + 'tower'):
                alive[b_name] = coords

        # Remove towers destroyed before time_seconds
        for obj in match_data.get('objectives', []):
            if obj.get('type') == 'building_kill' and obj.get('time', 99999) <= time_seconds:
                k = obj.get('key', '')
                if k in alive:
                    del alive[k]

        return alive

    def get_active_wards(self, all_wards: List[Dict], time_seconds: int, team: str) -> List[Dict]:
        """
        Find all active allied wards at time_seconds (placed <= t and died > t).
        """
        active = []
        for w in all_wards:
            if w.get('team') != team:
                continue
            placed = w.get('time', 0)
            left = w.get('left_time')
            if left is None:
                # If left_time is None, use lifespan or default 360s
                life = w.get('lifespan', 360)
                left = placed + life

            if placed <= time_seconds < left:
                active.append(w)
        return active

    def compute_allied_vision(self, alive_buildings: Dict[str, Tuple[float, float]],
                              active_wards: List[Dict],
                              hero_positions: Optional[List[Tuple[float, float]]] = None) -> np.ndarray:
        """
        Calculate smooth continuous vision/territory mask [0.0, 1.0] for the allied team.
        """
        # Start with zero probability of allied control
        allied_mask = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)

        # 1. Add buildings (Fountain, Ancient, Alive Towers)
        for name, (cx, cy) in alive_buildings.items():
            if 'fountain' in name:
                r = self.RADII['fountain']
            elif 'ancient' in name:
                r = self.RADII['ancient']
            else:
                r = self.RADII['tower']

            dist_sq = (self.grid_x - cx) ** 2 + (self.grid_y - cy) ** 2
            influence = np.exp(-dist_sq / (2.0 * (r / 2.0) ** 2))
            allied_mask = 1.0 - (1.0 - allied_mask) * (1.0 - influence)

        # 2. Add active allied wards
        for w in active_wards:
            wx, wy = w.get('x'), w.get('y')
            if wx is None or wy is None:
                continue
            w_type = w.get('type', 'observer')
            r = self.RADII['observer'] if w_type == 'observer' else self.RADII['sentry']

            dist_sq = (self.grid_x - wx) ** 2 + (self.grid_y - wy) ** 2
            influence = np.exp(-dist_sq / (2.0 * (r / 2.0) ** 2))
            allied_mask = 1.0 - (1.0 - allied_mask) * (1.0 - influence)

        # 3. Add heroes if provided
        if hero_positions:
            r = self.RADII['hero']
            for hx, hy in hero_positions:
                dist_sq = (self.grid_x - hx) ** 2 + (self.grid_y - hy) ** 2
                influence = np.exp(-dist_sq / (2.0 * (r / 2.0) ** 2))
                allied_mask = 1.0 - (1.0 - allied_mask) * (1.0 - influence)

        return np.clip(allied_mask, 0.0, 1.0)

    def compute_territory_masks(self, match_data: Dict, all_wards: List[Dict],
                                time_seconds: int, allied_team: str) -> Dict[str, np.ndarray]:
        """
        Generate both allied vision territory and the opposite team's negative area mask.

        Args:
            match_data: Match data containing building kills.
            all_wards: Extracted match ward events.
            time_seconds: Current match timestamp in seconds.
            allied_team: 'radiant' or 'dire'.

        Returns:
            Dict containing:
                'allied_vision': Allied vision mask [0, 1]
                'enemy_negative_territory': 1.0 - allied_vision (where enemy can place wards)
        """
        enemy_team = 'dire' if allied_team == 'radiant' else 'radiant'
        alive_buildings = self.get_alive_towers(match_data, time_seconds, allied_team)
        active_wards = self.get_active_wards(all_wards, time_seconds, allied_team)

        allied_vision = self.compute_allied_vision(alive_buildings, active_wards)
        enemy_negative = 1.0 - allied_vision

        return {
            'allied_vision': allied_vision,
            'enemy_negative_territory': enemy_negative
        }
