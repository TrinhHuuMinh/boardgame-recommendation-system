"""End-to-end training script for the Board Game Recommendation System."""

from __future__ import annotations

import time

from src.clustering import build_cluster_profiles, fit_elite_seeded_kmeans
from src.config import PipelineConfig
from src.features import build_feature_matrix
from src.preprocessing import load_and_preprocess
from src.recommender import BoardGameRecommender


def main() -> None:
    cfg = PipelineConfig()
    t0 = time.perf_counter()

    print(f"[1/4] Loading & preprocessing dataset from {cfg.data_path} ...")
    df = load_and_preprocess(cfg.data_path, config=cfg)
    print(f"      Loaded {len(df):,} board games.")

    print("[2/4] Building balanced hybrid features & TruncatedSVD embeddings ...")
    artifacts = build_feature_matrix(
        df,
        config=cfg,
        use_description_tfidf=True,
        handle_outliers=True,
        balance_blocks=True,
    )
    cum_var = float(artifacts.svd_explained_variance_ratio.sum()) * 100.0
    print(
        f"      Metadata vocab: {artifacts.meta_vocab_raw:,} -> {artifacts.meta_vocab_pareto:,} (Pareto 80%) | "
        f"Desc vocab: {artifacts.desc_vocab:,} | SVD dims: {artifacts.final_matrix.shape[1]} "
        f"({cum_var:.2f}% variance)"
    )

    print(f"[3/4] Fitting Elite-seeded K-Means (K={cfg.n_clusters}) & profiling clusters ...")
    labels, _ = fit_elite_seeded_kmeans(df, artifacts.final_matrix, config=cfg)
    df["cluster_id"] = labels
    profiles = build_cluster_profiles(df)

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    profiles.to_csv(cfg.reports_dir / "cluster_profiles.csv", index=False)
    personas = dict(zip(profiles["cluster_id"], profiles["persona"]))

    print(f"[4/4] Saving model artifacts to {cfg.artifacts_dir} ...")
    recommender = BoardGameRecommender(
        df=df,
        vectors=artifacts.final_matrix,
        config=cfg,
        cluster_personas=personas,
    )
    recommender.save(cfg.artifacts_dir)

    elapsed = time.perf_counter() - t0
    print(f"\nTraining completed in {elapsed:.2f}s.")
    print("\nDiscovered Board Game Segments:")
    print(
        profiles[
            ["cluster_id", "persona", "game_count", "avg_complexity", "median_play_time", "exemplar_games"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
