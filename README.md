# Dota 2 Ward Analysis & Player Profiling Tool

A Python toolkit for extracting, analyzing, and visualizing authentic ward placement data from Dota 2 matches and player replays using the OpenDota API.

## Features

- **Authentic Replay Extraction**: Extracts exact ward placements directly from players' `obs_log` and `sen_log`.
- **Dewarding & Lifespan Tracking**: Correlates placement events with `obs_left_log` and `sen_left_log` to detect dewards, killers, and exact ward lifespans.
- **Accurate Minimap Projection**: Accurately translates OpenDota Source 2 floating-point cell coordinates to the Dota 2 minimap.
- **Game Stage Segmentation**: Visualizes ward placements across critical game phases:
  - *Laning Stage* (0–10 min)
  - *Mid Game* (10–25 min)
  - *Late Game* (25+ min)
- **Player Profiling & Replay Analysis**: Analyze a player's replays across multiple games to discover their favorite ward spots, situational tendencies (playing from ahead vs. behind), and deward vulnerabilities using spatial clustering.
- **Local Replay Cache & Rate Limiting**: Caches match data in `.cache/` to prevent redundant network requests and automatically handles HTTP 429 backoff.
- **Headless Execution Safe**: Fully supported in CLI/headless Linux environments using the non-interactive `Agg` backend.

---

## Installation

1. Clone or download this repository:
```bash
git clone https://github.com/Lobotuerk/dota2-wards-analyzer.git
cd dota2-wards-analyzer
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

---

## Usage

### 1. Match Analysis (`main.py`)

Analyze a specific match by ID:
```bash
python main.py --match 8503709383
```

Batch analyze match IDs listed in `match_ids.txt`:
```bash
python main.py --file match_ids.txt
```

**Generated Outputs (saved in `results/match_<id>/`):**
- `results/match_<id>/wards.png`: Full match ward overlay with observers, sentries, and deward markers.
- `results/match_<id>/wards_starting.png`: Opening observer wards (first 2 obs placed per team, typically before min 1) with hero and timestamp callouts.
- `results/match_<id>/heatmap.png`: Ward density heatmap overlaid directly on the minimap.
- `results/match_<id>/wards_laning.png`: Wards placed in early game (0–10 min).
- `results/match_<id>/wards_mid_game.png`: Wards placed in mid game (10–25 min).
- `results/match_<id>/wards_late_game.png`: Wards placed in late game (25+ min).
- `results/match_<id>/analysis.txt`: Comprehensive report with team stats, deward rates, lifespans, and player ward counts.

---

### 2. Player Replay Profiling (`player_analyzer.py`)

Profile a specific player across their recent parsed replays by their Steam32 `account_id`:
```bash
python player_analyzer.py --player 100971733 --matches 15
```

**Generated Player Dossier Outputs (saved in `results/player_<id>/`):**
- `results/player_<id>/top_spots.png`: Minimap highlighting the player's top recurring ward spots (clustered by ~450 unit vision radius) with frequency badges and safety indicators.
- `results/player_<id>/situations.png`: Side-by-side comparison of where the player wards when their team is **Ahead** (> +2.5k gold lead) vs. when **Behind** (< -2.5k gold deficit).
- `results/player_<id>/starting_wards.png`: Opening observer wards placed by this player (pre-min 1).
- `results/player_<id>/dossier.txt`: Scouting report ranking their favorite spots, deward vulnerabilities, and game stage habits.

---

### 3. Team-Specific Ward Prediction (`evaluate_predictors.py`)

Train and benchmark both prediction paths across professional replays:
```bash
python evaluate_predictors.py --epochs 25
```

**Architecture:**
- **Territory Model (`territory_vision.py`)**: Defines opposite team territory as the negative complement of allied vision ($1.0 - \text{allied\_vision}$) using alive towers, active wards, and base control.
- **Unsupervised Game State Classifier (`game_state_classifier.py`)**: Clusters continuous match telemetry into tactical states (*Laning*, *Farming*, *Ahead/Aggressive*, *Behind/Defensive*) without manual labels. **Strictly uses GSI-compliant data observable from a live player perspective** (clock time, team kill score differential from HUD, allied/enemy tower counts from building health, allied territory %, and active allied observer wards; does not rely on hidden enemy net worth).
- **Path A (Statistical Parameterized KDE - `ward_predictor_kde.py`)**: Blends team-specific spatial priors with global state priors and filters with the live enemy territory mask.
- **Path B (Deep Learning FiLM U-Net - `ward_predictor_nn.py`)**: A PyTorch Convolutional U-Net that modulates spatial map features with team and game state embeddings via Feature-wise Linear Modulation (FiLM).

**Benchmark Outputs (saved in `results/predictor_evaluation/`):**
- `match_<id>_prediction_comparison.png`: 3-panel visualization showing Allied Negative Territory vs. Path A (KDE) vs. Path B (Neural Network) alongside true enemy wards.
- `benchmark_report.txt`: Quantitative accuracy metrics on held-out test wards.

---

### 4. Programmatic Python API

```python
from opendota_api import OpenDotaAPI
from map_visualizer import DotaMapVisualizer
from player_analyzer import PlayerWardProfiler

# Initialize API and Visualizer
api = OpenDotaAPI()
visualizer = DotaMapVisualizer(map_image_path="map.png")

# Fetch and extract authentic wards
match_data = api.get_match_data(8503709383)
wards = api.extract_ward_data(match_data)

print(f"Extracted {len(wards)} wards:")
for w in wards[:3]:
    print(f"[{w['time']}s] {w['team'].upper()} {w['type']} at ({w['x']:.1f}, {w['y']:.1f}) - Dewarded: {w['dewarded']}")

# Plot wards on minimap
fig = visualizer.plot_wards(wards, title="Match 8503709383 Ward Placements", save_path="wards.png")

# Cluster player spots across matches
profiler = PlayerWardProfiler(api=api, visualizer=visualizer)
player_wards = profiler.extract_player_wards_from_match(account_id=100971733, match_data=match_data)
clusters = profiler.cluster_ward_spots(player_wards)
print(f"Identified {len(clusters)} distinct strategic spots for this player.")
```

---

## Coordinate System

OpenDota's replay parser exports Source 2 floating-point **cell coordinates**:
$$\text{coordinate} = \text{cell} + \frac{\text{vec}}{128.0} = 128.0 + \frac{\text{world\_units}}{128.0}$$

- **Patch 7.33+ / 7.42 Map Range (Current Default, `--bounds expanded`)**:
  - Valve `dota_minimap_boundary`: `[-9472, +9472]` Hammer world units (span: 18,944 units).
  - Cell coordinates: `[54.0, 202.0]` on both X and Y axes (span: 148 cells).
  - Center (Mid lane / River): `(128.0, 128.0)`.
  $$\text{norm}_x = \frac{x - 54.0}{148.0}, \quad \text{norm}_y = \frac{y - 54.0}{148.0}$$

- **Legacy Pre-7.33 Map Range (`--bounds legacy`)**:
  - Valve `dota_minimap_boundary`: `[-8192, +8192]` Hammer world units (span: 16,384 units).
  - Cell coordinates: `[64.0, 192.0]` on both X and Y axes (span: 128 cells).
  $$\text{norm}_x = \frac{x - 64.0}{128.0}, \quad \text{norm}_y = \frac{y - 64.0}{128.0}$$

---

## Running Tests

Run the test suite with `pytest`:
```bash
pytest
```

---

## File Structure

```
wards_dota2/
├── main.py                  # CLI application for single match and batch analysis
├── player_analyzer.py       # Player profiling and situational spot clustering
├── opendota_api.py          # OpenDota API client with caching and deward tracking
├── map_visualizer.py        # Minimap coordinate projection, plotting, and heatmaps
├── map.png                  # Calibrated base Dota 2 map
├── match_ids.txt            # List of parsed match IDs for batch processing
├── examples.py              # Usage examples and data schema overview
├── requirements.txt         # Dependencies
├── pytest.ini               # Pytest configuration
└── tests/                   # Automated unit tests
    ├── test_opendota_api.py
    ├── test_map_visualizer.py
    └── test_player_analyzer.py
```
