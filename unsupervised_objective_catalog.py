"""
Unsupervised Objective Catalog Optimizer (Patch 7.42a).
Discovers the optimal number (K) and spatial locations of tactical objectives
directly from professional ward coordinates using K-Means and Silhouette Analysis.
Eliminates arbitrary heuristic rectangles and replaces them with data-driven
centers of tactical gravity.
"""

from typing import Dict, List, Tuple, Optional
import os
import json
import numpy as np
from scipy.cluster.vq import kmeans, vq
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, fcluster

from opendota_api import OpenDotaAPI


SENTRY_RADIUS_WORLD = 1000.0
SENTRY_RADIUS_CELLS = SENTRY_RADIUS_WORLD / 128.0


class UnsupervisedObjectiveCatalog:
    """
    Discovers, optimizes, and catalogs data-driven tactical objectives from match replays.
    """

    def __init__(self, k_clusters: int = 11, cluster_threshold_cells: float = SENTRY_RADIUS_CELLS):
        self.k_clusters = k_clusters
        self.cluster_threshold = cluster_threshold_cells
        self.centroids: Optional[np.ndarray] = None
        self.objectives: Dict[str, Dict] = {}
        self.api = OpenDotaAPI()

    def optimize_k(self, coords: np.ndarray, k_min: int = 4, k_max: int = 14) -> Dict:
        """
        Sweep K across [k_min, k_max] and return WCSS and Silhouette scores.
        """
        results = []
        n = len(coords)

        for k in range(k_min, k_max + 1):
            centroids, _ = kmeans(coords, k, iter=30, thresh=1e-5)
            labels, dists = vq(coords, centroids)
            wcss = float(np.sum(dists ** 2))

            # Approximate silhouette using sub-sampling for efficiency
            rng = np.random.default_rng(42)
            sample_idx = rng.choice(n, size=min(n, 500), replace=False)
            sil_scores = []
            for i in sample_idx:
                pt = coords[i]
                c_i = labels[i]
                same_pts = coords[labels == c_i]
                if len(same_pts) <= 1:
                    continue
                a = float(np.mean(np.hypot(same_pts[:, 0] - pt[0], same_pts[:, 1] - pt[1])))
                b = float(min(
                    np.mean(np.hypot(coords[labels == c_other][:, 0] - pt[0], coords[labels == c_other][:, 1] - pt[1]))
                    for c_other in np.unique(labels) if c_other != c_i
                ))
                sil_scores.append((b - a) / max(a, b))

            mean_sil = float(np.mean(sil_scores)) if sil_scores else 0.0
            results.append({
                'k': k,
                'wcss': wcss,
                'silhouette': mean_sil
            })

        best_k = max(results, key=lambda x: x['silhouette'])['k']
        return {'sweep': results, 'best_k': best_k}

    def _auto_label_objective(self, cx: float, cy: float) -> str:
        """Assign intuitive Dota 2 competitive landmark name to centroid coordinates."""
        if cx < 95 and cy > 155:
            return "North Roshan Pit & Twin Gate"
        elif cx > 155 and cy > 130:
            return "Dire Triangle & Tormentor"
        elif cx < 120 and cy < 100:
            return "Radiant Triangle & Tormentor"
        elif cx > 155 and cy < 105:
            return "South Lotus Pool & Tormentor"
        elif 110 <= cx <= 125 and 135 <= cy <= 155:
            return "Top River & Power Rune"
        elif 125 <= cx <= 145 and 105 <= cy <= 125:
            return "Bot River & Power Rune"
        elif 120 <= cx <= 135 and 120 <= cy <= 135:
            return "Mid Lane River Crossing"
        elif cx > 130 and cy > 150:
            return "Dire Main Jungle"
        elif cx < 105 and cy > 110:
            return "Radiant Main Jungle"
        elif cx > 140 and cy < 85:
            return "Radiant Safe Lane Camp Block"
        elif cx < 115 and cy > 175:
            return "Dire Safe Lane Outpost"
        else:
            return f"Tactical Sector ({cx:.0f}, {cy:.0f})"

    def fit(self, train_matches: List[Dict]):
        """
        Fit K-Means centroids and discover canonical cliffs inside each objective.
        """
        coords = []
        for d in train_matches:
            wds = self.api.extract_ward_data(d)
            for w in wds:
                if w.get('type') == 'observer' and w.get('x') is not None and w.get('y') is not None:
                    coords.append([float(w['x']), float(w['y'])])

        X = np.array(coords, dtype=np.float32)
        if len(X) == 0:
            return

        k = min(len(X), self.k_clusters)
        self.centroids, _ = kmeans(X, k, iter=50, thresh=1e-5)
        labels, dists = vq(X, self.centroids)

        self.objectives = {}
        for cid in range(len(self.centroids)):
            cx, cy = float(self.centroids[cid, 0]), float(self.centroids[cid, 1])
            c_pts = X[labels == cid]
            c_dists = dists[labels == cid]
            radius_cells = float(np.percentile(c_dists, 85)) if len(c_dists) > 0 else 18.0

            # Discover canonical cliffs inside this objective
            cliffs = []
            if len(c_pts) >= 4:
                d_p = pdist(c_pts)
                z = linkage(d_p, method='complete')
                c_lbls = fcluster(z, t=self.cluster_threshold, criterion='distance')
                counts = [(len(c_pts[c_lbls == i]), np.mean(c_pts[c_lbls == i], axis=0))
                          for i in np.unique(c_lbls)]
                counts.sort(key=lambda x: x[0], reverse=True)
                cliffs = [
                    {
                        'rank': rk,
                        'cell_x': float(c[1][0]),
                        'cell_y': float(c[1][1]),
                        'world_x': float((c[1][0] - 128.0) * 128.0),
                        'world_y': float((c[1][1] - 128.0) * 128.0),
                        'frequency': int(c[0])
                    }
                    for rk, c in enumerate(counts[:3], 1)
                ]

            label_name = self._auto_label_objective(cx, cy)
            # Ensure unique key
            obj_key = label_name if label_name not in self.objectives else f"{label_name} #{cid+1}"

            self.objectives[obj_key] = {
                'id': cid,
                'name': obj_key,
                'center_cell': (cx, cy),
                'center_world': (float((cx - 128.0) * 128.0), float((cy - 128.0) * 128.0)),
                'radius_cells': radius_cells,
                'radius_world': float(radius_cells * 128.0),
                'ward_count': len(c_pts),
                'ward_share_pct': float(len(c_pts) / len(X) * 100.0),
                'cliffs': cliffs
            }

    def save_catalog(self, filepath: str = "data/unsupervised_objective_catalog.json"):
        """Save the objective catalog to disk as JSON metadata."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.objectives, f, indent=2)

    def load_catalog(self, filepath: str = "data/unsupervised_objective_catalog.json"):
        """Load catalog from disk."""
        with open(filepath, 'r', encoding='utf-8') as f:
            self.objectives = json.load(f)
            self.k_clusters = len(self.objectives)
            self.centroids = np.array([v['center_cell'] for v in self.objectives.values()], dtype=np.float32)
