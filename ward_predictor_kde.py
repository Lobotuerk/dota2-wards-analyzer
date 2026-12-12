"""
Path A: Statistical / Parameterized 2D KDE Ward Predictor.
Combines team-specific and state-specific spatial priors, conditioned on the
opposite team's territory mask (negative of allied vision).
"""

from typing import Dict, List, Tuple, Optional
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from territory_vision import DotaTerritoryModel


class WardPredictorKDE:
    """
    Predicts enemy ward placement densities using Parameterized 2D Kernel Density Estimation (KDE)
    conditioned on the enemy team identity, the unsupervised game state, and the negative territory mask.
    """

    def __init__(self, grid_size: int = 64, territory_model: Optional[DotaTerritoryModel] = None):
        """
        Initialize the KDE predictor.

        Args:
            grid_size: Resolution of spatial prediction grid (default: 64x64).
            territory_model: Optional DotaTerritoryModel instance.
        """
        self.grid_size = grid_size
        self.territory_model = territory_model or DotaTerritoryModel(grid_size=grid_size)

        # Storage: team_id -> state_id -> list of (x, y) cell coordinates
        self.team_state_wards: Dict[str, Dict[int, List[Tuple[float, float]]]] = {}
        # Global fallback: state_id -> list of (x, y)
        self.global_state_wards: Dict[int, List[Tuple[float, float]]] = {}

    def add_ward_observation(self, team_id: str, state_id: int, x: float, y: float):
        """Record a historical ward placement for a specific team and game state."""
        if team_id not in self.team_state_wards:
            self.team_state_wards[team_id] = {}
        if state_id not in self.team_state_wards[team_id]:
            self.team_state_wards[team_id][state_id] = []
        self.team_state_wards[team_id][state_id].append((x, y))

        if state_id not in self.global_state_wards:
            self.global_state_wards[state_id] = []
        self.global_state_wards[state_id].append((x, y))

    def train_from_matches(self, ward_samples: List[Dict]):
        """
        Ingest a list of historical ward samples:
        Each sample dict contains: {'team_id': str, 'state_id': int, 'x': float, 'y': float}
        """
        for s in ward_samples:
            tid = str(s.get('team_id', 'unknown'))
            sid = int(s.get('state_id', 0))
            x, y = s.get('x'), s.get('y')
            if x is not None and y is not None:
                self.add_ward_observation(tid, sid, float(x), float(y))

    def _coords_to_density(self, coords: List[Tuple[float, float]], sigma: float = 2.5) -> np.ndarray:
        """Convert a list of (x, y) cell coordinates into a smoothed 2D density grid."""
        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        if not coords:
            # Uniform non-zero prior
            return np.ones((self.grid_size, self.grid_size), dtype=np.float32) / (self.grid_size ** 2)

        for x, y in coords:
            gx, gy = self.territory_model.cell_to_grid(x, y)
            grid[gy, gx] += 1.0

        # Apply Gaussian spatial smoothing kernel (KDE approximation)
        smoothed = gaussian_filter(grid, sigma=sigma, mode='constant', cval=0.0)
        total = np.sum(smoothed)
        if total > 0:
            smoothed /= total
        return smoothed

    def predict_density(self, enemy_team_id: str, state_id: int,
                        enemy_negative_territory: Optional[np.ndarray] = None,
                        prior_weight: float = 5.0) -> np.ndarray:
        """
        Generate spatial ward probability density conditioned on:
        P(Ward | Team, State, NegativeTerritory) = [alpha * P(Team, State) + (1-alpha) * P(State)] * Territory

        Args:
            enemy_team_id: Identifier of the enemy team.
            state_id: Unsupervised game state ID.
            enemy_negative_territory: Negative of allied vision mask [0, 1].
            prior_weight: Bayesian shrinkage constant for small sample sizes.

        Returns:
            Normalized 2D probability matrix of shape (grid_size, grid_size).
        """
        team_key = str(enemy_team_id)
        team_coords = self.team_state_wards.get(team_key, {}).get(state_id, [])
        global_coords = self.global_state_wards.get(state_id, [])

        n_team = len(team_coords)
        alpha = float(n_team) / (float(n_team) + prior_weight)

        global_density = self._coords_to_density(global_coords)

        if n_team > 0:
            team_density = self._coords_to_density(team_coords)
            base_density = alpha * team_density + (1.0 - alpha) * global_density
        else:
            base_density = global_density

        # Condition on the opposite team's negative territory area
        if enemy_negative_territory is not None:
            # Enemy territory mask acts as a spatial filter: wards are far more likely
            # to be placed where the enemy has had unobserved access/fog of war
            conditioned = base_density * (enemy_negative_territory ** 1.2 + 0.05)
        else:
            conditioned = base_density

        # Normalize
        total = np.sum(conditioned)
        if total > 0:
            conditioned /= total

        return conditioned

    def find_top_spots(self, density_grid: np.ndarray, top_k: int = 5,
                       min_distance: int = 3) -> List[Dict]:
        """
        Identify local maxima (hotspots) in the predicted probability grid.

        Returns:
            List of top predicted spots with cell coordinates and confidence scores.
        """
        # Local peak detection via maximum filter
        local_max = maximum_filter(density_grid, size=min_distance) == density_grid
        threshold = max(1e-6, float(np.mean(density_grid)) * 0.5)
        peaks = (density_grid >= threshold) & local_max

        peak_indices = np.argwhere(peaks)
        if len(peak_indices) == 0:
            flat_indices = np.argsort(density_grid.ravel())[::-1][:top_k]
            peak_indices = np.column_stack(np.unravel_index(flat_indices, density_grid.shape))

        peak_scores = [density_grid[r, c] for r, c in peak_indices]

        # Sort descending by probability density
        sorted_order = np.argsort(peak_scores)[::-1]

        spots = []
        for idx in sorted_order[:top_k]:
            r, c = peak_indices[idx]
            cell_x, cell_y = self.territory_model.grid_to_cell(int(c), int(r))
            score = float(peak_scores[idx])

            spots.append({
                'grid_x': int(c),
                'grid_y': int(r),
                'cell_x': round(cell_x, 1),
                'cell_y': round(cell_y, 1),
                'probability_density': round(score, 5)
            })

        return spots
