"""
Path B: Deep Learning Neural Spatial Ward Predictor using PyTorch.
Features a Convolutional Spatial Network with FiLM (Feature-wise Linear Modulation)
conditioning on Enemy Team Embedding, Unsupervised Game State, and Territory Masks.
"""

from typing import Dict, List, Tuple, Optional
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import maximum_filter

from territory_vision import DotaTerritoryModel


class FiLMBlock(nn.Module):
    """Feature-wise Linear Modulation: applies affine transformation (gamma * h + beta)."""
    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        self.fc = nn.Linear(cond_dim, channels * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma_beta = self.fc(cond)  # (batch, channels * 2)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return x * (1.0 + gamma) + beta


class WardPredictionUNet(nn.Module):
    """
    Conditioned Spatial Neural Network that maps Allied Vision + Enemy Negative Territory
    to a 2D Ward Placement Probability Map, conditioned on Team and Game State.
    Supports both discrete state indices and continuous neural latent state vectors.
    """
    def __init__(self, num_teams: int = 50, num_states: int = 16,
                 metrics_dim: int = 7, latent_dim: int = 16, embed_dim: int = 16):
        super().__init__()

        # Embeddings & Condition Projections
        self.team_embed = nn.Embedding(num_teams, embed_dim)
        self.state_embed = nn.Embedding(num_states, embed_dim)
        self.metrics_fc = nn.Linear(metrics_dim, embed_dim)
        self.latent_state_fc = nn.Linear(latent_dim, embed_dim)

        cond_dim = embed_dim * 3
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64)
        )

        # Spatial Encoder: takes 2 channels (allied vision, enemy negative territory)
        self.conv1 = nn.Conv2d(2, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)  # 64 -> 32
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)  # 32 -> 16
        self.bn3 = nn.BatchNorm2d(128)

        # FiLM conditioning at the bottleneck
        self.film = FiLMBlock(channels=128, cond_dim=64)

        # Spatial Decoder
        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)  # 16 -> 32
        self.bn_up1 = nn.BatchNorm2d(64)

        self.upconv2 = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1)   # 32 -> 64
        self.bn_up2 = nn.BatchNorm2d(32)

        self.out_conv = nn.Conv2d(32, 1, kernel_size=3, padding=1)

    def forward(self, spatial_map: torch.Tensor, team_idx: torch.Tensor,
                state_idx: torch.Tensor, metrics: torch.Tensor,
                latent_state: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass producing spatial probability logits.

        Args:
            spatial_map: (batch, 2, 64, 64) [allied_vision, enemy_territory]
            team_idx: (batch,) integer team index
            state_idx: (batch,) integer state index
            metrics: (batch, 7) float game metrics vector
            latent_state: Optional (batch, latent_dim) continuous neural state embedding

        Returns:
            (batch, 1, 64, 64) probability distribution over the grid.
        """
        # Build conditioning representation
        t_emb = self.team_embed(team_idx)
        if latent_state is not None:
            s_emb = F.relu(self.latent_state_fc(latent_state))
        else:
            s_emb = self.state_embed(state_idx)
        m_emb = F.relu(self.metrics_fc(metrics))
        cond = torch.cat([t_emb, s_emb, m_emb], dim=1)
        cond = self.cond_mlp(cond)

        # Spatial encoding
        h1 = F.relu(self.bn1(self.conv1(spatial_map)))
        h2 = F.relu(self.bn2(self.conv2(h1)))
        h3 = F.relu(self.bn3(self.conv3(h2)))

        # Condition with FiLM
        h3 = self.film(h3, cond)

        # Spatial decoding
        u1 = F.relu(self.bn_up1(self.upconv1(h3)))
        u2 = F.relu(self.bn_up2(self.upconv2(u1)))
        logits = self.out_conv(u2)  # (batch, 1, 64, 64)

        # Soft spatial mask: modulate with enemy negative territory (channel 1)
        enemy_mask = spatial_map[:, 1:2, :, :]
        # Masked spatial softmax to ensure valid 2D probability distribution
        masked_logits = logits + torch.log(enemy_mask + 1e-4)
        b, c, h, w = masked_logits.shape
        probs = F.softmax(masked_logits.view(b, -1), dim=1).view(b, c, h, w)

        return probs


class WardPredictorNN:
    """
    High-level manager for training and querying the Neural Ward Predictor.
    """

    def __init__(self, grid_size: int = 64, territory_model: Optional[DotaTerritoryModel] = None,
                 device: Optional[str] = None):
        self.grid_size = grid_size
        self.territory_model = territory_model or DotaTerritoryModel(grid_size=grid_size)

        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.team_to_idx: Dict[str, int] = {}
        self.model: Optional[WardPredictionUNet] = None

    def _get_team_idx(self, team_id: str) -> int:
        tid = str(team_id)
        if tid not in self.team_to_idx:
            self.team_to_idx[tid] = len(self.team_to_idx)
        return self.team_to_idx[tid]

    def train_model(self, samples: List[Dict], epochs: int = 25, lr: float = 1e-3) -> float:
        """
        Train the neural network on a list of ward placement snapshot samples.

        Each sample in samples must provide:
            - 'spatial_map': (2, 64, 64) numpy array
            - 'team_id': str or int
            - 'state_id': int
            - 'metrics': (7,) numpy array
            - 'target_x': float (cell coordinate of placed ward)
            - 'target_y': float (cell coordinate of placed ward)

        Returns:
            Final training epoch loss.
        """
        if not samples:
            return 0.0

        # Build team dictionary
        for s in samples:
            self._get_team_idx(s['team_id'])

        num_teams = max(10, len(self.team_to_idx) + 5)
        num_states = 6

        self.model = WardPredictionUNet(
            num_teams=num_teams,
            num_states=num_states,
            metrics_dim=7,
            embed_dim=16
        ).to(self.device)

        # Prepare PyTorch Tensors
        maps_list, teams_list, states_list, metrics_list, targets_list = [], [], [], [], []
        latents_list = []
        has_latents = any(s.get('latent_state') is not None for s in samples)

        for s in samples:
            maps_list.append(s['spatial_map'])
            teams_list.append(self._get_team_idx(s['team_id']))
            states_list.append(s['state_id'])
            metrics_list.append(s['metrics'])
            if has_latents:
                val = s.get('latent_state')
                if val is not None:
                    latents_list.append(np.array(val, dtype=np.float32))
                else:
                    latents_list.append(np.zeros(16, dtype=np.float32))

            # Create 2D Gaussian ground truth target
            tg = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
            gx, gy = self.territory_model.cell_to_grid(s['target_x'], s['target_y'])
            # Place smoothed Gaussian target around actual ward position
            y_coords, x_coords = np.ogrid[:self.grid_size, :self.grid_size]
            dist_sq = (x_coords - gx) ** 2 + (y_coords - gy) ** 2
            tg = np.exp(-dist_sq / (2.0 * 1.8 ** 2))
            tg /= np.sum(tg)
            targets_list.append(tg)

        t_maps = torch.tensor(np.array(maps_list, dtype=np.float32), device=self.device)
        t_teams = torch.tensor(np.array(teams_list, dtype=np.int64), device=self.device)
        t_states = torch.tensor(np.array(states_list, dtype=np.int64), device=self.device)
        t_metrics = torch.tensor(np.array(metrics_list, dtype=np.float32), device=self.device)
        t_targets = torch.tensor(np.array(targets_list, dtype=np.float32), device=self.device).unsqueeze(1)

        if has_latents:
            t_latents = torch.tensor(np.array(latents_list, dtype=np.float32), device=self.device)
            dataset = torch.utils.data.TensorDataset(t_maps, t_teams, t_states, t_metrics, t_targets, t_latents)
        else:
            dataset = torch.utils.data.TensorDataset(t_maps, t_teams, t_states, t_metrics, t_targets)

        loader = torch.utils.data.DataLoader(dataset, batch_size=min(16, len(samples)), shuffle=True)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        self.model.train()

        final_loss = 0.0
        for epoch in range(epochs):
            total_loss = 0.0
            for batch in loader:
                optimizer.zero_grad()
                if has_latents:
                    b_maps, b_teams, b_states, b_metrics, b_targets, b_latents = batch
                    pred_probs = self.model(b_maps, b_teams, b_states, b_metrics, latent_state=b_latents)
                else:
                    b_maps, b_teams, b_states, b_metrics, b_targets = batch
                    pred_probs = self.model(b_maps, b_teams, b_states, b_metrics)

                # KL divergence loss between predicted distribution and target heatmap
                kl_loss = F.kl_div(torch.log(pred_probs + 1e-7), b_targets, reduction='batchmean')
                kl_loss.backward()
                optimizer.step()
                total_loss += kl_loss.item()

            final_loss = total_loss / len(loader)

        return float(final_loss)

    def predict_density(self, spatial_map: np.ndarray, enemy_team_id: str,
                        state_id: int, metrics: np.ndarray,
                        latent_state: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Generate spatial ward probability density using the trained neural network.

        Returns:
            Normalized 2D probability matrix of shape (grid_size, grid_size).
        """
        if self.model is None:
            # Fallback uniform
            return np.ones((self.grid_size, self.grid_size), dtype=np.float32) / (self.grid_size ** 2)

        self.model.eval()
        team_idx = self._get_team_idx(enemy_team_id)

        t_map = torch.tensor(spatial_map, dtype=torch.float32, device=self.device).unsqueeze(0)
        t_team = torch.tensor([team_idx], dtype=torch.int64, device=self.device)
        t_state = torch.tensor([state_id], dtype=torch.int64, device=self.device)
        t_metrics = torch.tensor(metrics, dtype=torch.float32, device=self.device).unsqueeze(0)
        t_latent = torch.tensor(latent_state, dtype=torch.float32, device=self.device).unsqueeze(0) if latent_state is not None else None

        with torch.no_grad():
            probs = self.model(t_map, t_team, t_state, t_metrics, latent_state=t_latent)

        density = probs.squeeze().cpu().numpy()
        return density / (np.sum(density) + 1e-7)

    def find_top_spots(self, density_grid: np.ndarray, top_k: int = 5,
                       min_distance: int = 3) -> List[Dict]:
        """
        Identify local maxima (hotspots) in the predicted probability grid.
        """
        local_max = maximum_filter(density_grid, size=min_distance) == density_grid
        threshold = max(1e-6, float(np.mean(density_grid)) * 0.5)
        peaks = (density_grid >= threshold) & local_max

        peak_indices = np.argwhere(peaks)
        if len(peak_indices) == 0:
            # Fallback to top cells directly if no distinct peaks found
            flat_indices = np.argsort(density_grid.ravel())[::-1][:top_k]
            peak_indices = np.column_stack(np.unravel_index(flat_indices, density_grid.shape))

        peak_scores = [density_grid[r, c] for r, c in peak_indices]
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
