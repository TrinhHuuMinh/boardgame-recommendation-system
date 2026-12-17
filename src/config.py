"""Configuration and hyperparameters for the Board Game Recommendation System."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class PipelineConfig:
    """Centralized configuration for preprocessing, modeling, and recommendation."""

    # Paths
    data_path: Path = PROJECT_ROOT / "data" / "bgg_dataset_enriched.csv"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    reports_dir: Path = PROJECT_ROOT / "reports"
    figures_dir: Path = PROJECT_ROOT / "reports" / "figures"

    # Outlier clipping & numerical columns
    numerical_cols: Tuple[str, ...] = (
        "Play Time",
        "Min Age",
        "Min Players",
        "Max Players",
        "Complexity Average",
    )
    log_scale_cols: Tuple[str, ...] = ("Play Time", "Max Players")
    clip_upper_quantile: float = 0.99

    # TF-IDF & Feature Fusion
    meta_min_df: int = 3
    meta_pareto_threshold: float = 0.80
    desc_max_features: int = 3000
    desc_min_df: int = 5

    # Balanced block weights (applied after per-block L2 normalization)
    weight_meta: float = 0.55
    weight_desc: float = 0.25
    weight_num: float = 0.20

    # Dimensionality Reduction
    svd_components: int = 250
    random_state: int = 42

    # Elite-seeded Clustering
    n_clusters: int = 8
    elite_quantile: float = 0.80
    reference_year: int = 2026

    # Recommendation & Re-ranking
    default_top_n: int = 10
    rank_alpha: float = 0.25
    complexity_gamma: float = 0.15
    complexity_tolerance: float = 1.0
    cluster_soft_boost: float = 0.05
    mmr_lambda: float = 0.82

    # Vibe keyword patterns extracted from game descriptions
    vibe_patterns: Dict[str, str] = field(
        default_factory=lambda: {
            "vibechaos": r"\b(chaos|bluff|deceiv|deception|betray|hidden|traitor|lie|steal)\b",
            "vibebrainburn": r"\b(strateg|tactic|think|plan|complex|heavy|optimize|calculate)\b",
            "vibecozy": r"\b(cozy|family|relax|party|simple|light|kid|casual|laugh)\b",
            "vibeepic": r"\b(epic|story|campaign|narrative|adventure|explore|rpg|monster)\b",
        }
    )
