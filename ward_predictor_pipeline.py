"""
Unified end-to-end pipeline for team-specific ward prediction.
Integrates Territory Negative Masks -> Unsupervised State Classification -> Path A (KDE) & Path B (Neural Network).
Supports Unsupervised Team Tactical Profiling and single-channel non-redundant spatial maps.
"""

from typing import Dict, List, Tuple, Optional
import os
import glob
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from territory_vision import DotaTerritoryModel
from game_state_classifier import UnsupervisedGameStateClassifier
from neural_state_encoder import NeuralGameStateEncoder
from team_profiler import TeamStyleProfiler
from ward_predictor_kde import WardPredictorKDE
from ward_predictor_nn import WardPredictorNN
from candidate_anchor_predictor import CandidateAnchorPredictor
from unsupervised_objective_catalog import UnsupervisedObjectiveCatalog
from objective_ward_predictor import TacticalObjectivePredictor, TACTICAL_OBJECTIVES
from vision_presence_classifier import VisionPresenceClassifier
from live_production_advisor import LiveDewardAdvisor
from map_visualizer import DotaMapVisualizer
from opendota_api import OpenDotaAPI


class WardPredictorPipeline:
    """
    End-to-end orchestrator for training and predicting enemy ward locations.
    Evaluates Path A (KDE), Path B (Neural U-Net), Candidate Anchor POIs (Diverse NMS),
    Unsupervised K=11 Objective Catalog, and Real-Time Vision Presence Filter.
    """

    def __init__(self, grid_size: int = 64, n_states: int = 6,
                 in_channels: int = 1,
                 state_encoder_type: str = "neural",
                 use_team_profiles: bool = True,
                 num_anchors: int = 45,
                 map_image_path: str = "map.png"):
        self.grid_size = grid_size
        self.n_states = n_states
        self.in_channels = in_channels
        self.state_encoder_type = state_encoder_type
        self.use_team_profiles = use_team_profiles
        self.num_anchors = num_anchors
        self.territory_model = DotaTerritoryModel(grid_size=grid_size)

        if state_encoder_type == "neural":
            self.neural_encoder = NeuralGameStateEncoder(n_clusters=n_states, latent_dim=16)
            self.state_classifier = None
        else:
            self.neural_encoder = None
            self.state_classifier = UnsupervisedGameStateClassifier(n_clusters=n_states)

        self.team_profiler = TeamStyleProfiler(n_archetypes=4) if use_team_profiles else None
        self.predictor_kde = WardPredictorKDE(grid_size=grid_size, territory_model=self.territory_model)
        self.predictor_nn = WardPredictorNN(
            grid_size=grid_size,
            in_channels=in_channels,
            territory_model=self.territory_model
        )

        # Advanced Production & Tactical Modules
        self.anchor_predictor = CandidateAnchorPredictor(num_anchors=num_anchors)
        self.objective_catalog = UnsupervisedObjectiveCatalog(k_clusters=11)
        self.objective_predictor = TacticalObjectivePredictor()
        self.presence_classifier = VisionPresenceClassifier()
        self.live_advisor = LiveDewardAdvisor(self.presence_classifier, self.objective_predictor)

        self.visualizer = DotaMapVisualizer(map_image_path=map_image_path, bound_mode="expanded")
        self.api = OpenDotaAPI()

    def build_dataset_from_matches(self, match_data_list: List[Dict]) -> Tuple[List[Dict], np.ndarray]:
        """
        Extract spatial snapshots, territory masks, and feature vectors from matches.
        """
        samples = []
        features_list = []

        for match_data in match_data_list:
            mid = match_data.get('match_id', 0)
            wards = self.api.extract_ward_data(match_data)
            obs_wards = [w for w in wards if w.get('type') == 'observer' and w.get('x') is not None and w.get('y') is not None]

            rad_id = str(match_data.get('radiant_team_id') or 'Radiant')
            dire_id = str(match_data.get('dire_team_id') or 'Dire')

            for w in obs_wards:
                enemy_side = w.get('team', 'radiant')
                allied_side = 'dire' if enemy_side == 'radiant' else 'radiant'
                enemy_team_id = rad_id if enemy_side == 'radiant' else dire_id

                t = w.get('time', 0)

                # 1. Compute territory masks
                masks = self.territory_model.compute_territory_masks(
                    match_data=match_data,
                    all_wards=wards,
                    time_seconds=t,
                    allied_team=allied_side
                )

                allied_vis = masks['allied_vision']
                enemy_neg = masks['enemy_negative_territory']

                terr_pct = float(np.mean(allied_vis > 0.3))
                active_allied_count = len(self.territory_model.get_active_wards(wards, t, allied_side))

                # 2. Extract feature vector
                feat = UnsupervisedGameStateClassifier.extract_features(
                    match_data=match_data,
                    time_seconds=t,
                    allied_team=allied_side,
                    allied_territory_pct=terr_pct,
                    active_allied_wards=active_allied_count
                )
                features_list.append(feat)

                # Spatial map: 1 channel (enemy negative territory) or 2 channels (allied + enemy)
                if self.in_channels == 1:
                    spatial_map = enemy_neg[np.newaxis, :, :]
                else:
                    spatial_map = np.stack([allied_vis, enemy_neg], axis=0)

                samples.append({
                    'match_id': mid,
                    'time': t,
                    'enemy_team_id': enemy_team_id,
                    'enemy_side': enemy_side,
                    'allied_side': allied_side,
                    'spatial_map': spatial_map,
                    'enemy_negative_territory': enemy_neg,
                    'metrics': feat,
                    'target_x': float(w['x']),
                    'target_y': float(w['y']),
                    'ward_event': w
                })

        return samples, np.array(features_list, dtype=np.float32)

    def train(self, match_data_list: List[Dict], nn_epochs: int = 25) -> Dict:
        """
        Train the entire pipeline on historical matches.
        """
        print(f"Extracting snapshots across {len(match_data_list)} matches...")
        samples, features = self.build_dataset_from_matches(match_data_list)
        print(f"Extracted {len(samples)} valid ward placement snapshots.")

        # 1. Unsupervised Team Profiling
        if self.use_team_profiles and self.team_profiler:
            print("Extracting unsupervised team tactical style profiles...")
            self.team_profiler.fit_team_profiles(match_data_list, self.api)
            for s in samples:
                s['team_profile'] = self.team_profiler.get_team_profile(s['enemy_team_id'])
        else:
            for s in samples:
                s['team_profile'] = None

        # 2. Unsupervised State Representation
        if self.state_encoder_type == "neural":
            print(f"Training Neural Game State Autoencoder ({self.n_states} learned states)...")
            self.neural_encoder.train_encoder(features, epochs=35)
            for s in samples:
                sid, slabel, z_lat = self.neural_encoder.encode(s['metrics'])
                s['state_id'] = sid
                s['state_label'] = slabel
                s['latent_state'] = z_lat
            discovered_labels = self.neural_encoder.state_labels
        else:
            print(f"Clustering {self.n_states} unsupervised macro game states (K-Means)...")
            self.state_classifier.fit(features)
            for s in samples:
                sid, slabel = self.state_classifier.predict(s['metrics'])
                s['state_id'] = sid
                s['state_label'] = slabel
                s['latent_state'] = None
            discovered_labels = self.state_classifier.state_labels

        # 3. Train Path A: Parameterized KDE
        print("Training Path A: Parameterized 2D KDE...")
        kde_samples = [
            {'team_id': s['enemy_team_id'], 'state_id': s['state_id'], 'x': s['target_x'], 'y': s['target_y']}
            for s in samples
        ]
        self.predictor_kde.train_from_matches(kde_samples)

        # 4. Train Path B: PyTorch Neural Spatial Model
        print(f"Training Path B: Deep Learning FiLM U-Net ({nn_epochs} epochs, in_channels={self.in_channels})...")
        nn_samples = [
            {
                'spatial_map': s['spatial_map'],
                'team_id': s['enemy_team_id'],
                'state_id': s['state_id'],
                'metrics': s['metrics'],
                'latent_state': s.get('latent_state'),
                'team_profile': s.get('team_profile'),
                'target_x': s['target_x'],
                'target_y': s['target_y']
            }
            for s in samples
        ]
        final_loss = self.predictor_nn.train_model(nn_samples, epochs=nn_epochs)
        print(f"Neural model training complete. Final loss: {final_loss:.4f}")

        # 5. Train Advanced Tactical Modules
        print("Training Candidate Anchor POI Predictor (Diverse NMS)...")
        self.anchor_predictor.train(match_data_list, epochs=nn_epochs)

        print("Fitting Unsupervised Objective Catalog (K=11)...")
        self.objective_catalog.fit(match_data_list)

        print("Fitting Tactical Objective Predictor...")
        self.objective_predictor.fit(match_data_list)

        print("Training Real-Time Vision Presence Classifier...")
        self.presence_classifier.train(match_data_list, epochs=max(10, nn_epochs))

        return {
            'total_samples': len(samples),
            'unique_teams': len(set(s['enemy_team_id'] for s in samples)),
            'states_discovered': discovered_labels,
            'nn_final_loss': final_loss,
            'objectives_discovered': len(self.objective_catalog.objectives)
        }

    def predict(self, match_data: Dict, all_wards: List[Dict],
                time_seconds: int, allied_team: str,
                enemy_team_id: Optional[str] = None) -> Dict:
        """
        Run inference on a live game snapshot to predict enemy ward locations.
        """
        enemy_side = 'dire' if allied_team == 'radiant' else 'radiant'
        if enemy_team_id is None:
            if enemy_side == 'radiant':
                enemy_team_id = str(match_data.get('radiant_team_id') or 'Radiant')
            else:
                enemy_team_id = str(match_data.get('dire_team_id') or 'Dire')

        # 1. Compute live territory masks
        masks = self.territory_model.compute_territory_masks(
            match_data=match_data,
            all_wards=all_wards,
            time_seconds=time_seconds,
            allied_team=allied_team
        )
        allied_vis = masks['allied_vision']
        enemy_neg = masks['enemy_negative_territory']

        # 2. Extract live metrics & predict state
        terr_pct = float(np.mean(allied_vis > 0.3))
        active_wards = len(self.territory_model.get_active_wards(all_wards, time_seconds, allied_team))
        metrics = UnsupervisedGameStateClassifier.extract_features(
            match_data=match_data,
            time_seconds=time_seconds,
            allied_team=allied_team,
            allied_territory_pct=terr_pct,
            active_allied_wards=active_wards
        )

        if self.state_encoder_type == "neural":
            state_id, state_label, latent_state = self.neural_encoder.encode(metrics)
        else:
            state_id, state_label = self.state_classifier.predict(metrics)
            latent_state = None

        # 3. Extract team tactical profile
        if self.use_team_profiles and self.team_profiler:
            team_profile = self.team_profiler.get_team_profile(enemy_team_id)
            arch_id, arch_label = self.team_profiler.get_team_archetype(enemy_team_id)
        else:
            team_profile = None
            arch_label = "Standard Team"

        # 4. Path A: Statistical Parameterized KDE
        density_kde = self.predictor_kde.predict_density(
            enemy_team_id=enemy_team_id,
            state_id=state_id,
            enemy_negative_territory=enemy_neg
        )
        spots_kde = self.predictor_kde.find_top_spots(density_kde, top_k=5)

        # 5. Path B: Deep Learning FiLM U-Net
        spatial_map = enemy_neg[np.newaxis, :, :] if self.in_channels == 1 else np.stack([allied_vis, enemy_neg], axis=0)
        density_nn = self.predictor_nn.predict_density(
            spatial_map=spatial_map,
            enemy_team_id=enemy_team_id,
            state_id=state_id,
            metrics=metrics,
            latent_state=latent_state,
            team_profile=team_profile
        )
        spots_nn = self.predictor_nn.find_top_spots(density_nn, top_k=5)

        # 6. Candidate Anchor POI Prediction (Diverse NMS & Tower Proximity)
        top_anchors = self.anchor_predictor.predict_top_anchors(
            match_data=match_data,
            all_wards=all_wards,
            time_seconds=time_seconds,
            allied_team=allied_team,
            top_k=5,
            diverse_nms=True
        )

        # 7. Real-Time Tactical Objective & Vision Presence
        active_obj = self.objective_predictor.infer_active_objective(match_data, time_seconds, allied_team)
        p_vision = self.presence_classifier.predict_presence_probability(
            match_data=match_data,
            all_wards=all_wards,
            time_seconds=time_seconds,
            allied_team=allied_team,
            objective_name=active_obj
        )
        obj_spots = self.objective_predictor.predict_objective_sentries(active_obj, top_k=3)

        # 8. Macro Rotation Target
        live_advice = self.live_advisor.get_live_advice(
            gsi_payload=match_data,
            all_known_wards=all_wards,
            allied_team=allied_team
        )

        return {
            'time_seconds': time_seconds,
            'allied_team': allied_team,
            'enemy_team_id': enemy_team_id,
            'enemy_side': enemy_side,
            'enemy_archetype': arch_label,
            'state_id': state_id,
            'state_label': state_label,
            'latent_state': latent_state,
            'team_profile': team_profile,
            'allied_vision': allied_vis,
            'enemy_negative_territory': enemy_neg,
            'path_a_kde': {
                'density': density_kde,
                'top_spots': spots_kde
            },
            'path_b_nn': {
                'density': density_nn,
                'top_spots': spots_nn
            },
            'candidate_anchors': top_anchors,
            'objective_advice': {
                'active_objective': active_obj,
                'p_vision': p_vision,
                'action': 'DEWARD_NOW' if p_vision >= 0.50 else 'SAVE_SENTRY',
                'hud_message': f"DEWARD ALERT ({p_vision*100:.0f}% Vision)" if p_vision >= 0.50 else f"Vision unlikely ({p_vision*100:.0f}%)",
                'top_spots': obj_spots
            },
            'macro_rotation_target': live_advice.get('macro_rotation_target')
        }

    def visualize_prediction_comparison(self, prediction_result: Dict,
                                        actual_enemy_wards: Optional[List[Dict]] = None,
                                        save_path: Optional[str] = None) -> plt.Figure:
        """
        Render a 3-panel side-by-side diagnostic image.
        """
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24, 8), dpi=150)

        t_sec = prediction_result['time_seconds']
        state_lbl = prediction_result['state_label']
        enemy_team = prediction_result['enemy_team_id']
        enemy_arch = prediction_result.get('enemy_archetype', 'Standard')
        allied_team = prediction_result['allied_team'].title()

        title_super = (
            f"Enemy Ward Predictor - {allied_team} Perspective at {t_sec//60}:{t_sec%60:02d}\n"
            f"Inferred State: [{state_lbl}] | Opponent Team: {enemy_team} ({enemy_arch})"
        )
        fig.suptitle(title_super, fontsize=15, fontweight='bold', y=0.98)

        # --- Panel 1: Negative Area & Territory ---
        if self.visualizer.map_image:
            ax1.imshow(self.visualizer.map_image, extent=[0, 1, 0, 1], aspect='equal')
        ax1.imshow(prediction_result['enemy_negative_territory'], cmap='magma',
                   extent=[0, 1, 0, 1], origin='lower', alpha=0.55)
        ax1.set_title("Opposite Team Negative Territory Area\n(Inverted Allied Vision Mask)", fontsize=12, fontweight='bold')
        ax1.set_xticks([]); ax1.set_yticks([])

        # Sentry True Sight radius in normalized coordinates (1000 units / 18944 total span)
        sentry_radius_norm = 1000.0 / 18944.0

        # --- Panel 2: Path A (Statistical KDE) ---
        if self.visualizer.map_image:
            ax2.imshow(self.visualizer.map_image, extent=[0, 1, 0, 1], aspect='equal')
        ax2.imshow(prediction_result['path_a_kde']['density'], cmap='plasma',
                   extent=[0, 1, 0, 1], origin='lower', alpha=0.6)
        for i, s in enumerate(prediction_result['path_a_kde']['top_spots'], 1):
            nx, ny = self.visualizer.normalize_coordinates(s['cell_x'], s['cell_y'])
            circle = plt.Circle((nx, ny), radius=sentry_radius_norm, color='#10b981',
                                fill=True, alpha=0.12, linestyle='--', linewidth=1.2, zorder=4)
            border = plt.Circle((nx, ny), radius=sentry_radius_norm, color='#10b981',
                                fill=False, linestyle='--', linewidth=1.5, alpha=0.85, zorder=4)
            ax2.add_patch(circle)
            ax2.add_patch(border)
            ax2.scatter(nx, ny, s=180, c='#10b981', edgecolors='#ffffff', linewidth=2.0, zorder=5)
            ax2.text(nx, ny, f"#{i}", color='#ffffff', fontsize=8, fontweight='bold', ha='center', va='center', zorder=6)
        ax2.set_title("Path A: Parameterized 2D KDE\n(Circles = 1,000 Unit Sentry True Sight)", fontsize=12, fontweight='bold')
        ax2.set_xticks([]); ax2.set_yticks([])

        # --- Panel 3: Path B (Neural Network) ---
        if self.visualizer.map_image:
            ax3.imshow(self.visualizer.map_image, extent=[0, 1, 0, 1], aspect='equal')
        ax3.imshow(prediction_result['path_b_nn']['density'], cmap='plasma',
                   extent=[0, 1, 0, 1], origin='lower', alpha=0.6)
        for i, s in enumerate(prediction_result['path_b_nn']['top_spots'], 1):
            nx, ny = self.visualizer.normalize_coordinates(s['cell_x'], s['cell_y'])
            circle = plt.Circle((nx, ny), radius=sentry_radius_norm, color='#6366f1',
                                fill=True, alpha=0.12, linestyle='--', linewidth=1.2, zorder=4)
            border = plt.Circle((nx, ny), radius=sentry_radius_norm, color='#6366f1',
                                fill=False, linestyle='--', linewidth=1.5, alpha=0.85, zorder=4)
            ax3.add_patch(circle)
            ax3.add_patch(border)
            ax3.scatter(nx, ny, s=180, c='#6366f1', edgecolors='#ffffff', linewidth=2.0, zorder=5)
            ax3.text(nx, ny, f"#{i}", color='#ffffff', fontsize=8, fontweight='bold', ha='center', va='center', zorder=6)
        ax3.set_title(f"Path B: Deep Learning FiLM U-Net\n(Style Profile: {enemy_arch})", fontsize=12, fontweight='bold')
        ax3.set_xticks([]); ax3.set_yticks([])

        # Ground truth enemy wards
        if actual_enemy_wards:
            for w in actual_enemy_wards:
                if w.get('x') is not None and w.get('y') is not None:
                    nx, ny = self.visualizer.normalize_coordinates(w['x'], w['y'])
                    for ax, color in [(ax1, '#f59e0b'), (ax2, '#f59e0b'), (ax3, '#f59e0b')]:
                        ax.scatter(nx, ny, marker='*', s=250, c=color, edgecolors='#000000',
                                   linewidth=1.5, zorder=7, label="True Enemy Ward" if ax == ax1 else None)

            handles, labels = ax1.get_legend_handles_labels()
            if handles:
                ax1.legend(handles, labels, loc='upper right', facecolor='#0f172a', labelcolor='#ffffff')

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=180, bbox_inches='tight')
            print(f"Prediction comparison saved to {save_path}")

        return fig
