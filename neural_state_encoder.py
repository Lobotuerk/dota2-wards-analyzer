"""
Neural Game State Encoder for Dota 2.
Learns continuous latent state embeddings and flexible discrete clusters from GSI telemetry
using a deep autoencoder with cluster regularization.
"""

from typing import Dict, List, Tuple, Optional
import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class StateAutoencoderNet(nn.Module):
    """
    Autoencoder that compresses 7D GSI telemetry into a rich continuous latent state vector
    and predicts soft cluster memberships over K flexible learned states.
    """
    def __init__(self, input_dim: int = 7, latent_dim: int = 16, n_clusters: int = 6):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters

        # Encoder: 7 -> 32 -> latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.GELU(),
            nn.BatchNorm1d(32),
            nn.Linear(32, latent_dim),
            nn.LayerNorm(latent_dim)
        )

        # Cluster assignment head: latent_dim -> K states
        self.cluster_head = nn.Linear(latent_dim, n_clusters)

        # Decoder: latent_dim -> 32 -> 7 (reconstruction)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.GELU(),
            nn.Linear(32, input_dim)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            Tuple of (latent_embedding, cluster_logits, reconstructed_x)
        """
        z = self.encoder(x)
        cluster_logits = self.cluster_head(z)
        recon_x = self.decoder(z)
        return z, cluster_logits, recon_x


class NeuralGameStateEncoder:
    """
    Manager class for training and deploying the Neural Game State Encoder.
    Replaces rigid manual clusters with learned, continuous & multi-state representations.
    """

    def __init__(self, n_clusters: int = 6, latent_dim: int = 16,
                 device: Optional[str] = None):
        self.n_clusters = n_clusters
        self.latent_dim = latent_dim

        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = StateAutoencoderNet(
            input_dim=7,
            latent_dim=latent_dim,
            n_clusters=n_clusters
        ).to(self.device)

        self.state_labels: Dict[int, str] = {}
        self.cluster_centroids: Optional[np.ndarray] = None
        self.is_trained = False

    def train_encoder(self, features: np.ndarray, epochs: int = 40, lr: float = 2e-3) -> float:
        """
        Train the neural autoencoder on a batch of GSI feature vectors.

        Args:
            features: (N, 7) array of extracted GSI feature vectors.
            epochs: Training epochs.
            lr: Learning rate.

        Returns:
            Final reconstruction loss.
        """
        if len(features) < self.n_clusters:
            self.is_trained = True
            return 0.0

        t_data = torch.tensor(features, dtype=torch.float32, device=self.device)
        dataset = torch.utils.data.TensorDataset(t_data)
        batch_size = min(32, max(8, len(features) // 4))
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.model.train()

        final_loss = 0.0
        for epoch in range(epochs):
            total_loss = 0.0
            for (bx,) in loader:
                optimizer.zero_grad()
                z, cluster_logits, recon_x = self.model(bx)

                # Reconstruction loss (MSE)
                mse_loss = F.mse_loss(recon_x, bx)

                # Uniform entropy regularization over cluster assignment to prevent cluster collapse
                p = F.softmax(cluster_logits, dim=-1)
                avg_p = p.mean(dim=0)
                entropy_reg = -torch.sum(avg_p * torch.log(avg_p + 1e-7))

                loss = mse_loss - 0.05 * entropy_reg
                loss.backward()
                optimizer.step()
                total_loss += mse_loss.item()

            final_loss = total_loss / len(loader)

        self.is_trained = True
        self._compute_centroids_and_labels(features)
        return float(final_loss)

    def _compute_centroids_and_labels(self, features: np.ndarray):
        """
        Compute centroids in original feature space and assign semantic labels to each cluster.
        """
        self.model.eval()
        t_data = torch.tensor(features, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            _, cluster_logits, _ = self.model(t_data)
            assignments = torch.argmax(cluster_logits, dim=-1).cpu().numpy()

        centroids = []
        for k in range(self.n_clusters):
            pts = features[assignments == k]
            if len(pts) > 0:
                c = np.mean(pts, axis=0)
            else:
                c = np.zeros(7, dtype=np.float32)
            centroids.append(c)

            # Descriptive label generation
            t_norm = c[0]
            kill_diff = c[1]
            tower_diff = c[4]

            if t_norm < 0.20:
                stage = "Early Laning"
            elif t_norm < 0.40:
                stage = "Mid-Laning / Transition"
            elif t_norm < 0.70:
                stage = "Mid Game Objectives"
            else:
                stage = "Late Game / Highground"

            if tower_diff > 0.25 or kill_diff > 0.5:
                trend = "Ahead (Aggressive Siege)"
            elif tower_diff < -0.25 or kill_diff < -0.5:
                trend = "Behind (Defensive Turtle)"
            elif abs(tower_diff) <= 0.10:
                trend = "Even (Farming / Balanced)"
            else:
                trend = "Slight Lead" if tower_diff > 0 else "Slight Deficit"

            self.state_labels[k] = f"{stage} | {trend}"

        self.cluster_centroids = np.array(centroids, dtype=np.float32)

    def encode(self, feature_vector: np.ndarray) -> Tuple[int, str, np.ndarray]:
        """
        Encode a single 7D GSI feature vector.

        Returns:
            Tuple of (discrete_state_id, state_label, continuous_latent_embedding).
        """
        if not self.is_trained:
            # Fallback heuristic
            return 0, "Laning Phase", np.zeros(self.latent_dim, dtype=np.float32)

        self.model.eval()
        feat = feature_vector.reshape(1, -1)
        t_feat = torch.tensor(feat, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            z, cluster_logits, _ = self.model(t_feat)
            state_id = int(torch.argmax(cluster_logits, dim=-1).item())

        label = self.state_labels.get(state_id, f"Learned State {state_id}")
        latent_vec = z.squeeze(0).cpu().numpy()
        return state_id, label, latent_vec

    def save(self, filepath: str):
        """Save weights and cluster labels."""
        torch.save({
            'model_state': self.model.state_dict(),
            'n_clusters': self.n_clusters,
            'latent_dim': self.latent_dim,
            'state_labels': self.state_labels,
            'centroids': self.cluster_centroids.tolist() if self.cluster_centroids is not None else None
        }, filepath)

    def load(self, filepath: str):
        """Load weights and cluster labels."""
        ckpt = torch.load(filepath, map_location=self.device)
        self.n_clusters = ckpt['n_clusters']
        self.latent_dim = ckpt['latent_dim']
        self.model = StateAutoencoderNet(
            input_dim=7,
            latent_dim=self.latent_dim,
            n_clusters=self.n_clusters
        ).to(self.device)
        self.model.load_state_dict(ckpt['model_state'])
        self.state_labels = ckpt['state_labels']
        if ckpt['centroids']:
            self.cluster_centroids = np.array(ckpt['centroids'], dtype=np.float32)
        self.is_trained = True
