"""Offline evaluation metrics and ablation benchmark for board game recommendation."""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Set

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import Normalizer

from src.clustering import fit_elite_seeded_kmeans
from src.config import PipelineConfig
from src.features import build_feature_matrix
from src.recommender import BoardGameRecommender


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _overlap_ratio(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def sample_evaluation_queries(
    df: pd.DataFrame, n_queries: int = 500, random_state: int = 42
) -> np.ndarray:
    """Sample a reproducible evaluation set of games with valid mechanics, categories, and families."""
    eligible = df.index[
        (df["Users Rated"] >= 100)
        & (df["Mechanics_Set"].apply(len) > 0)
        & (df["Category_Set"].apply(len) > 0)
    ].to_numpy()
    rng = np.random.default_rng(random_state)
    size = min(n_queries, len(eligible))
    return rng.choice(eligible, size=size, replace=False)


def evaluate_recommender(
    name: str,
    df: pd.DataFrame,
    eval_vectors: np.ndarray,
    query_indices: np.ndarray,
    recommend_fn: Callable[[int, int], np.ndarray],
    top_k: int = 10,
) -> Dict[str, object]:
    """Compute relevance, complexity alignment, diversity, coverage, and latency metrics."""
    mech_jaccards: List[float] = []
    cat_overlaps: List[float] = []
    family_hits: List[float] = []
    complexity_maes: List[float] = []
    ild_scores: List[float] = []
    recommended_catalog: Set[int] = set()

    complexities = df["Complexity_Clean"].to_numpy(dtype=np.float32)
    mech_sets = df["Mechanics_Set"].tolist()
    cat_sets = df["Category_Set"].tolist()
    fam_sets = df["Family_Set"].tolist()

    t0 = time.perf_counter()
    for q_idx in query_indices:
        q = int(q_idx)
        recs = recommend_fn(q, top_k)
        if len(recs) == 0:
            continue

        recommended_catalog.update(int(r) for r in recs)

        # 1. Gameplay & thematic relevance
        q_mechs = mech_sets[q]
        q_cats = cat_sets[q]
        mech_jaccards.append(float(np.mean([_jaccard(q_mechs, mech_sets[r]) for r in recs])))
        cat_overlaps.append(float(np.mean([_overlap_ratio(q_cats, cat_sets[r]) for r in recs])))

        # 2. Held-out proxy ground truth (boardgamefamily was excluded from features)
        q_fam = fam_sets[q]
        if q_fam:
            hit = any(bool(q_fam & fam_sets[r]) for r in recs)
            family_hits.append(1.0 if hit else 0.0)

        # 3. Complexity alignment (MAE@K — lower is better)
        complexity_maes.append(
            float(np.mean(np.abs(complexities[q] - complexities[recs])))
        )

        # 4. Intra-List Diversity (1 - mean pairwise cosine sim on shared eval space)
        if len(recs) >= 2:
            sub_vecs = eval_vectors[recs]
            sim_mat = sub_vecs @ sub_vecs.T
            triu = sim_mat[np.triu_indices(len(recs), k=1)]
            ild_scores.append(float(1.0 - np.mean(triu)))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    avg_latency_ms = elapsed_ms / max(len(query_indices), 1)
    coverage_pct = 100.0 * len(recommended_catalog) / len(df)

    return {
        "Model": name,
        "Mechanics Jaccard@10": round(float(np.mean(mech_jaccards)), 4),
        "Category Overlap@10": round(float(np.mean(cat_overlaps)), 4),
        "Held-out Family Hit@10": round(float(np.mean(family_hits)), 4),
        "Complexity MAE@10": round(float(np.mean(complexity_maes)), 4),
        "Intra-List Diversity@10": round(float(np.mean(ild_scores)), 4),
        "Catalog Coverage (%)": round(coverage_pct, 2),
        "Latency (ms/query)": round(avg_latency_ms, 2),
    }


def run_ablation_study(
    df: pd.DataFrame,
    config: PipelineConfig | None = None,
    n_queries: int = 500,
) -> pd.DataFrame:
    """Benchmark 4 progressive model variants on the same stratified query set."""
    cfg = config or PipelineConfig()
    query_indices = sample_evaluation_queries(df, n_queries=n_queries, random_state=cfg.random_state)

    # Shared neutral feature space for fair Intra-List Diversity measurement across models
    upgraded_artifacts = build_feature_matrix(
        df,
        config=cfg,
        use_description_tfidf=True,
        handle_outliers=True,
        balance_blocks=True,
    )
    eval_vectors = upgraded_artifacts.final_matrix

    results: List[Dict[str, object]] = []

    # Model 1: Simple TF-IDF Baseline (Mechanics + Category + Domains, cosine only)
    baseline_corpus = (
        df["Mechanics_Clean"] + " " + df["Category_Clean"] + " " + df["Domains_Clean"]
    )
    tfidf_base = TfidfVectorizer(min_df=3, stop_words="english").fit_transform(baseline_corpus)
    tfidf_base = Normalizer(norm="l2").fit_transform(tfidf_base)

    def _baseline_rec(q: int, k: int) -> np.ndarray:
        sims = (tfidf_base @ tfidf_base[q].T).toarray().ravel()
        sims[q] = -1.0
        top = np.argpartition(sims, -k)[-k:]
        return top[np.argsort(sims[top])[::-1]]

    results.append(
        evaluate_recommender(
            "1. Baseline (TF-IDF Cosine)",
            df,
            eval_vectors,
            query_indices,
            _baseline_rec,
        )
    )

    # Model 2: v1 Prototype (Original Colab: unweighted hstack, raw MinMax, hard K=8 cluster)
    v1_artifacts = build_feature_matrix(
        df,
        config=cfg,
        use_description_tfidf=False,
        handle_outliers=False,
        balance_blocks=False,
    )
    v1_labels, _ = fit_elite_seeded_kmeans(df, v1_artifacts.final_matrix, config=cfg)
    df_v1 = df.copy()
    df_v1["cluster_id"] = v1_labels
    rec_v1 = BoardGameRecommender(df_v1, v1_artifacts.final_matrix, config=cfg)

    def _v1_rec(q: int, k: int) -> np.ndarray:
        out = rec_v1.recommend_by_index(
            q,
            top_n=k,
            alpha=0.30,
            gamma=0.15,
            hard_cluster_filter=True,
            use_mmr=False,
            include_explanations=False,
        )
        return out["Index"].to_numpy(dtype=int) if not out.empty else np.array([], dtype=int)

    results.append(
        evaluate_recommender(
            "2. v1 Prototype (Hard-Cluster SVD)",
            df_v1,
            eval_vectors,
            query_indices,
            _v1_rec,
        )
    )

    # Model 3: v2 Upgraded Hybrid (Outlier-safe + Balanced Blocks + Desc TF-IDF + Global Soft Cluster)
    v2_labels, _ = fit_elite_seeded_kmeans(df, eval_vectors, config=cfg)
    df_v2 = df.copy()
    df_v2["cluster_id"] = v2_labels
    rec_v2 = BoardGameRecommender(df_v2, eval_vectors, config=cfg)

    def _v2_rec(q: int, k: int) -> np.ndarray:
        out = rec_v2.recommend_by_index(
            q,
            top_n=k,
            hard_cluster_filter=False,
            use_mmr=False,
            include_explanations=False,
        )
        return out["Index"].to_numpy(dtype=int) if not out.empty else np.array([], dtype=int)

    results.append(
        evaluate_recommender(
            "3. v2 Hybrid SVD (Balanced + Global)",
            df_v2,
            eval_vectors,
            query_indices,
            _v2_rec,
        )
    )

    # Model 4: v3 Final Production (v2 + MMR Diversity Re-ranking)
    def _v3_rec(q: int, k: int) -> np.ndarray:
        out = rec_v2.recommend_by_index(
            q,
            top_n=k,
            hard_cluster_filter=False,
            use_mmr=True,
            include_explanations=False,
        )
        return out["Index"].to_numpy(dtype=int) if not out.empty else np.array([], dtype=int)

    results.append(
        evaluate_recommender(
            "4. v3 Final (Hybrid SVD + MMR)",
            df_v2,
            eval_vectors,
            query_indices,
            _v3_rec,
        )
    )

    return pd.DataFrame(results)
