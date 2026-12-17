"""Feature engineering: Pareto-filtered TF-IDF, description TF-IDF, balanced fusion, and SVD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import Normalizer

from src.config import PipelineConfig
from src.preprocessing import build_scaled_numerical_matrix


@dataclass
class FeatureArtifacts:
    """Container for fitted feature representations and diagnostic metadata."""

    final_matrix: np.ndarray
    svd_explained_variance_ratio: np.ndarray
    meta_vocab_raw: int
    meta_vocab_pareto: int
    desc_vocab: int


def _pareto_filter_tfidf(
    matrix: csr_matrix, threshold: float
) -> Tuple[csr_matrix, np.ndarray]:
    """Keep top TF-IDF terms contributing up to ``threshold`` of cumulative weight."""
    word_scores = np.asarray(matrix.sum(axis=0)).ravel()
    sorted_indices = np.argsort(word_scores)[::-1]
    sorted_scores = word_scores[sorted_indices]
    total = float(sorted_scores.sum())
    if total <= 0:
        return matrix, np.arange(matrix.shape[1])
    cumulative_ratio = np.cumsum(sorted_scores) / total
    elite_indices = sorted_indices[cumulative_ratio <= threshold]
    if len(elite_indices) == 0:
        elite_indices = sorted_indices[:1]
    return matrix[:, elite_indices], elite_indices


def build_feature_matrix(
    df: pd.DataFrame,
    config: PipelineConfig | None = None,
    use_description_tfidf: bool = True,
    handle_outliers: bool = True,
    balance_blocks: bool = True,
) -> FeatureArtifacts:
    """Build L2-normalized hybrid SVD embeddings for all board games.

    Supports ablation toggles (``use_description_tfidf``, ``handle_outliers``,
    ``balance_blocks``) so prototype vs. upgraded pipelines can be benchmarked cleanly.
    """
    cfg = config or PipelineConfig()

    # 1. Structured metadata TF-IDF + Pareto pruning
    meta_vec = TfidfVectorizer(min_df=cfg.meta_min_df, stop_words="english")
    meta_raw = meta_vec.fit_transform(df["metadata_soup"])
    meta_elite, _ = _pareto_filter_tfidf(meta_raw, cfg.meta_pareto_threshold)

    # 2. Numerical features (outlier-safe or raw MinMax for ablation)
    num_scaled = build_scaled_numerical_matrix(
        df, config=cfg, handle_outliers=handle_outliers
    )
    num_sparse = csr_matrix(num_scaled)

    # 3. Optional free-text description TF-IDF
    blocks = []
    desc_vocab = 0
    l2_norm = Normalizer(norm="l2")

    if balance_blocks:
        meta_block = l2_norm.fit_transform(meta_elite) * cfg.weight_meta
        num_block = l2_norm.fit_transform(num_sparse) * cfg.weight_num
        blocks.extend([meta_block, num_block])
        if use_description_tfidf:
            desc_vec = TfidfVectorizer(
                min_df=cfg.desc_min_df,
                max_features=cfg.desc_max_features,
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True,
            )
            desc_raw = desc_vec.fit_transform(df["Desc_Clean"])
            desc_vocab = desc_raw.shape[1]
            desc_block = l2_norm.fit_transform(desc_raw) * cfg.weight_desc
            blocks.append(desc_block)
    else:
        # Reproduces original unweighted hstack behavior for ablation comparison
        blocks.extend([meta_elite, num_sparse])

    hybrid_matrix = hstack(blocks, format="csr")

    # 4. Dimensionality reduction via TruncatedSVD + L2 normalization
    n_components = min(cfg.svd_components, hybrid_matrix.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=cfg.random_state)
    reduced_matrix = svd.fit_transform(hybrid_matrix)
    final_matrix = Normalizer(norm="l2").fit_transform(reduced_matrix).astype(np.float32)

    return FeatureArtifacts(
        final_matrix=final_matrix,
        svd_explained_variance_ratio=svd.explained_variance_ratio_,
        meta_vocab_raw=meta_raw.shape[1],
        meta_vocab_pareto=meta_elite.shape[1],
        desc_vocab=desc_vocab,
    )
