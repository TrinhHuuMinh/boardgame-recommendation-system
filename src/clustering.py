"""Elite-seeded K-Means clustering and automated cluster profiling."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.config import PipelineConfig


def fit_elite_seeded_kmeans(
    df: pd.DataFrame,
    vectors: np.ndarray,
    config: PipelineConfig | None = None,
    n_clusters: int | None = None,
) -> Tuple[np.ndarray, KMeans]:
    """Fit K-Means centroids on top-rated/established ('elite') games, then assign all games.

    Seeding centroids on the top quantile of established games prevents noisy, sparsely
    rated titles from pulling cluster centers away from canonical board game archetypes.
    """
    cfg = config or PipelineConfig()
    k = n_clusters or cfg.n_clusters

    age = np.maximum(1, cfg.reference_year - df["Year Published"].to_numpy())
    elite_score = (
        age
        * np.log10(df["Users Rated"].to_numpy() + 1.0)
        * df["Rating Average"].to_numpy()
    )
    threshold = float(np.quantile(elite_score, cfg.elite_quantile))
    elite_mask = elite_score >= threshold
    elite_vectors = vectors[elite_mask]

    km_elite = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=30,
        random_state=cfg.random_state,
    )
    km_elite.fit(elite_vectors)

    km_full = KMeans(
        n_clusters=k,
        init=km_elite.cluster_centers_,
        n_init=1,
        random_state=cfg.random_state,
    )
    labels = km_full.fit_predict(vectors)
    return labels, km_full


def evaluate_cluster_counts(
    df: pd.DataFrame,
    vectors: np.ndarray,
    k_values: List[int],
    config: PipelineConfig | None = None,
    sample_size: int = 4000,
) -> pd.DataFrame:
    """Compute inertia and cosine silhouette score across candidate K values."""
    cfg = config or PipelineConfig()
    rows = []
    for k in k_values:
        labels, km = fit_elite_seeded_kmeans(df, vectors, config=cfg, n_clusters=k)
        sil = float(
            silhouette_score(
                vectors,
                labels,
                metric="cosine",
                sample_size=min(sample_size, len(vectors)),
                random_state=cfg.random_state,
            )
        )
        rows.append(
            {
                "k": k,
                "inertia": float(km.inertia_),
                "silhouette_cosine": round(sil, 4),
            }
        )
    return pd.DataFrame(rows)


def build_cluster_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Generate human-readable summary profiles for each discovered cluster."""
    rows: List[Dict[str, object]] = []
    for cluster_id, group in df.groupby("cluster_id"):
        mech_counts: Counter = Counter()
        cat_counts: Counter = Counter()
        for m_set in group["Mechanics_Set"]:
            mech_counts.update(m_set)
        for c_set in group["Category_Set"]:
            cat_counts.update(c_set)

        top_mechs = [m for m, _ in mech_counts.most_common(3)]
        top_cats = [c for c, _ in cat_counts.most_common(3)]
        exemplars = (
            group.sort_values("Users Rated", ascending=False)["Name"].head(3).tolist()
        )
        persona = " / ".join(top_cats[:2]) if top_cats else f"Cluster {cluster_id}"

        rows.append(
            {
                "cluster_id": int(cluster_id),
                "persona": persona,
                "game_count": int(len(group)),
                "share_pct": round(100.0 * len(group) / len(df), 1),
                "avg_complexity": round(float(group["Complexity_Clean"].mean()), 2),
                "median_play_time": int(group["Play Time"].median()),
                "avg_rating": round(float(group["Rating Average"].mean()), 2),
                "top_mechanics": ", ".join(top_mechs),
                "top_categories": ", ".join(top_cats),
                "exemplar_games": ", ".join(exemplars),
            }
        )
    return pd.DataFrame(rows).sort_values("cluster_id").reset_index(drop=True)
