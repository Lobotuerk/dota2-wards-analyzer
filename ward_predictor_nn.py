"""
Path B: Deep Learning Neural Spatial Ward Predictor using PyTorch.
Features a Convolutional Spatial Network with FiLM (Feature-wise Linear Modulation)
conditioning on Unsupervised Team Style Profiles, Unsupervised Game States, and Territory Masks.
Supports both 1-channel (non-redundant) and 2-channel spatial tensors.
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
    Conditioned Spatial Neural Network mapping Territory Masks to a 2D Ward Placement Heatmap.
    Conditioned on Unsupervised Team Profile Vectors and Unsupervised Game State Embeddings via FiLM.
    """
    def __init__(self, in_channels: int = 1, num_teams: int = 50, num_states: int = 16,
                 metrics_dim: int = 7, latent_dim: int = 16, team_profile_dim: int = 8,
                 embed_dim: int = 16):
        super().__init__()
        self.in_channels = in_channels

        # Embeddings & Projections
        self.team_embed = nn.Embedding(num_teams, embed_dim)
        self.team_profile_fc = nn.Linear(team_profile_dim, embed_dim)
        self.state_embed = nn.Embedding(num_states, embed_dim)
        self.metrics_fc = nn.Linear(metrics_dim, embed_dim)
        self.latent_state_fc = nn.Linear(latent_dim, embed_dim)

        cond_dim = embed_dim * 3
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64)
        )

        # Spatial Encoder: 1-channel (enemy_negative_territory) or 2-channels
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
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
                latent_state: Optional[torch.Tensor] = None,
                team_profile: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass producing spatial probability distribution.

        Args:
            spatial_map: (batch, in_channels, 64, 64)
            team_idx: (batch,) team integer
            state_idx: (batch,) state integer
            metrics: (batch, 7) GSI metrics
            latent_state: Optional (batch, 16) continuous state vector
            team_profile: Optional (batch, 8) continuous team style vector
        """
        if team_profile is not None:
            t_emb = F.relu(self.team_profile_fc(team_profile))
        else:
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

        # Modulate with enemy negative territory (mask is channel 0 if 1-channel, or channel 1 if 2-channels)
        mask_idx = 0 if self.in_channels == 1 else 1
        enemy_mask = spatial_map[:, mask_idx:mask_idx+1, :, :]
        masked_logits = logits + torch.log(enemy_mask + 1e-4)
        b, c, h, w = masked_logits.shape
        probs = F.softmax(masked_logits.view(b, -1), dim=1).view(b, c, h, w)

        return probs


class WardPredictorNN:
    """
    High-level manager for training and querying the Neural Ward Predictor.
    """

    def __init__(self, grid_size: int = 64, in_channels: int = 1,
                 territory_model: Optional[DotaTerritoryModel] = None,
                 device: Optional[str] = None):
        self.grid_size = grid_size
        self.in_channels = in_channels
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
        """
        if not samples:
            return 0.0

        for s in samples:
            self._get_team_idx(s['team_id'])

        num_teams = max(10, len(self.team_to_idx) + 5)
        num_states = 16

        self.model = WardPredictionUNet(
            in_channels=self.in_channels,
            num_teams=num_teams,
            num_states=num_states,
            metrics_dim=7,
            latent_dim=16,
            team_profile_dim=8,
            embed_dim=16
        ).to(self.device)

        maps_list, teams_list, states_list, metrics_list, targets_list = [], [], [], [], []
        latents_list, profiles_list = [], []

        has_latents = any(s.get('latent_state') is not None for s in samples)
        has_profiles = any(s.get('team_profile') is not None for s in samples)

        for s in samples:
            # Check spatial map channels
            s_map = s['spatial_map']
            if s_map.ndim == 2:
                s_map = s_map[np.newaxis, :, :]
            elif s_map.shape[0] > self.in_channels:
                # If 2 channels provided but in_channels==1, select enemy_negative_territory (channel 1)
                s_map = s_map[1:2, :, :] if self.in_channels == 1 else s_map

            maps_list.append(s_map)
            teams_list.append(self._get_team_idx(s['team_id']))
            states_list.append(s['state_id'])
            metrics_list.append(s['metrics'])

            if has_latents:
                val = s.get('latent_state')
                latents_list.append(np.array(val, dtype=np.float32) if val is not None else np.zeros(16, dtype=np.float32))

            if has_profiles:
                p_val = s.get('team_profile')
                profiles_list.append(np.array(p_val, dtype=np.float32) if p_val is not None else np.zeros(8, dtype=np.float32))

            # 2D Gaussian ground truth target
            tg = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
            gx, gy = self.territory_model.cell_to_grid(s['target_x'], s['target_y'])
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

        tensors = [t_maps, t_teams, t_states, t_metrics, t_targets]
        if has_latents:
            tensors.append(torch.tensor(np.array(latents_list, dtype=np.float32), device=self.device))
        if has_profiles:
            tensors.append(torch.tensor(np.array(profiles_list, dtype=np.float32), device=self.device))

        dataset = torch.utils.data.TensorDataset(*tensors)
        loader = torch.utils.data.DataLoader(dataset, batch_size=min(16, len(samples)), shuffle=True)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-5)
        self.model.train()

        final_loss = 0.0
        for epoch in range(epochs):
            total_loss = 0.0
            for batch in loader:
                optimizer.zero_grad()
                b_maps, b_teams, b_states, b_metrics, b_targets = batch[:5]
                b_latent = batch[5] if has_latents else None
                idx_prof = 6 if has_latents and has_profiles else (5 if has_profiles else None)
                b_prof = batch[idx_prof] if idx_prof is not None else None

                pred_probs = self.model(
                    b_maps, b_teams, b_states, b_metrics,
                    latent_state=b_latent,
                    team_profile=b_prof
                )

                kl_loss = F.kl_div(torch.log(pred_probs + 1e-7), b_targets, reduction='batchmean')
                kl_loss.backward()
                optimizer.step()
                total_loss += kl_loss.item()

            final_loss = total_loss / len(loader)

        return float(final_loss)

    def predict_density(self, spatial_map: np.ndarray, enemy_team_id: str,
                        state_id: int, metrics: np.ndarray,
                        latent_state: Optional[np.ndarray] = None,
                        team_profile: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Generate spatial ward probability density using the trained neural network.
        """
        if self.model is None:
            return np.ones((self.grid_size, self.grid_size), dtype=np.float32) / (self.grid_size ** 2)

        self.model.eval()
        team_idx = self._get_team_idx(enemy_team_id)

        # Format spatial map to match in_channels
        s_map = spatial_map
        if s_map.ndim == 2:
            s_map = s_map[np.newaxis, :, :]
        elif s_map.shape[0] > self.in_channels:
            s_map = s_map[1:2, :, :] if self.in_channels == 1 else s_map

        t_map = torch.tensor(s_map, dtype=torch.float32, device=self.device).unsqueeze(0)
        t_team = torch.tensor([team_idx], dtype=torch.int64, device=self.device)
        t_state = torch.tensor([state_id], dtype=torch.int64, device=self.device)
        t_metrics = torch.tensor(metrics, dtype=torch.float32, device=self.device).unsqueeze(0)
        t_latent = torch.tensor(latent_state, dtype=torch.float32, device=self.device).unsqueeze(0) if latent_state is not None else None
        t_prof = torch.tensor(team_profile, dtype=torch.float32, device=self.device).unsqueeze(0) if team_profile is not None else None

        with torch.no_grad():
            probs = self.model(
                t_map, t_team, t_state, t_metrics,
                latent_state=t_latent,
                team_profile=t_prof
            )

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
