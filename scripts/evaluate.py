"""Run offline ablation study, clustering diagnostics, and generate portfolio charts."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.clustering import (
    build_cluster_profiles,
    evaluate_cluster_counts,
    fit_elite_seeded_kmeans,
)
from src.config import PipelineConfig
from src.evaluation import run_ablation_study
from src.features import build_feature_matrix
from src.preprocessing import load_and_preprocess


plt.rcParams.update(
    {
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def plot_svd_variance(explained_ratio: np.ndarray, out_path) -> None:
    cum_var = np.cumsum(explained_ratio) * 100.0
    dims = np.arange(1, len(cum_var) + 1)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(dims, cum_var, color="#2563EB", linewidth=2.2)
    ax.axhline(cum_var[-1], color="#64748B", linestyle="--", linewidth=1.1)
    ax.scatter([dims[-1]], [cum_var[-1]], color="#DC2626", zorder=5)
    ax.annotate(
        f"{dims[-1]} dims = {cum_var[-1]:.2f}% variance",
        xy=(dims[-1], cum_var[-1]),
        xytext=(dims[-1] * 0.58, cum_var[-1] - 12),
        arrowprops={"arrowstyle": "->", "color": "#DC2626"},
        fontweight="bold",
        color="#1E293B",
    )
    ax.set_title("TruncatedSVD Cumulative Explained Variance", fontweight="bold")
    ax.set_xlabel("Number of SVD Components")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_k_selection(k_df: pd.DataFrame, chosen_k: int, out_path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(k_df["k"], k_df["inertia"], marker="o", color="#2563EB", linewidth=2)
    ax1.axvline(chosen_k, color="#DC2626", linestyle="--", alpha=0.75, label=f"Selected K={chosen_k}")
    ax1.set_title("Elbow Curve (Inertia)", fontweight="bold")
    ax1.set_xlabel("Number of Clusters (K)")
    ax1.set_ylabel("Within-Cluster Sum of Squares")
    ax1.legend()
    ax1.grid(alpha=0.25)

    ax2.plot(k_df["k"], k_df["silhouette_cosine"], marker="s", color="#059669", linewidth=2)
    ax2.axvline(chosen_k, color="#DC2626", linestyle="--", alpha=0.75, label=f"Selected K={chosen_k}")
    ax2.set_title("Cosine Silhouette Score", fontweight="bold")
    ax2.set_xlabel("Number of Clusters (K)")
    ax2.set_ylabel("Silhouette Score (Cosine)")
    ax2.legend()
    ax2.grid(alpha=0.25)

    fig.suptitle("Elite-Seeded K-Means Cluster Count Diagnostics", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_cluster_map(
    df: pd.DataFrame, vectors: np.ndarray, profiles: pd.DataFrame, out_path
) -> None:
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(df), size=min(6000, len(df)), replace=False)
    coords = PCA(n_components=2, random_state=42).fit_transform(vectors[sample_idx])
    labels = df["cluster_id"].to_numpy()[sample_idx]
    personas = dict(zip(profiles["cluster_id"], profiles["persona"]))

    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    for cid in sorted(personas.keys()):
        mask = labels == cid
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=8,
            alpha=0.45,
            color=cmap(cid % 10),
            label=f"C{cid}: {personas[cid][:30]}",
        )
    ax.set_title("2D Projection of Board Game Clusters (Elite-Seeded K-Means, K=8)", fontweight="bold")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.legend(markerscale=2.2, frameon=True, fontsize=8, loc="best")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_ablation_comparison(ablation_df: pd.DataFrame, out_path) -> None:
    models = [m.split(". ", 1)[-1] for m in ablation_df["Model"]]
    x = np.arange(len(models))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    colors = ["#94A3B8", "#F59E0B", "#2563EB", "#059669"]

    metrics = [
        ("Held-out Family Hit@10", "Held-out Family Hit@10 (Higher = Better)"),
        ("Complexity MAE@10", "Complexity MAE@10 (Lower = Better)"),
        ("Intra-List Diversity@10", "Intra-List Diversity@10 (Higher = Better)"),
    ]

    for ax, (col, title) in zip(axes, metrics):
        vals = ablation_df[col].to_numpy()
        bars = ax.bar(x, vals, color=colors, width=0.58)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(vals) * 0.02,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        ax.set_title(title, fontweight="bold", fontsize=9.5)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=18, ha="right", fontsize=8)
        ax.set_ylim(0, max(vals) * 1.18)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Offline Ablation Study (500 Stratified Query Games)", fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = PipelineConfig()
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading & preprocessing dataset ...")
    df = load_and_preprocess(cfg.data_path, config=cfg)

    print("[2/4] Building upgraded features & generating SVD + Clustering diagnostics ...")
    artifacts = build_feature_matrix(
        df,
        config=cfg,
        use_description_tfidf=True,
        handle_outliers=True,
        balance_blocks=True,
    )
    plot_svd_variance(
        artifacts.svd_explained_variance_ratio,
        cfg.figures_dir / "svd_explained_variance.png",
    )

    k_df = evaluate_cluster_counts(df, artifacts.final_matrix, k_values=[4, 6, 8, 10, 12], config=cfg)
    k_df.to_csv(cfg.reports_dir / "k_selection.csv", index=False)
    plot_k_selection(k_df, cfg.n_clusters, cfg.figures_dir / "k_selection.png")

    labels, _ = fit_elite_seeded_kmeans(df, artifacts.final_matrix, config=cfg)
    df["cluster_id"] = labels
    profiles = build_cluster_profiles(df)
    profiles.to_csv(cfg.reports_dir / "cluster_profiles.csv", index=False)
    plot_cluster_map(df, artifacts.final_matrix, profiles, cfg.figures_dir / "cluster_map.png")

    print("[3/4] Running 4-model Offline Ablation Study (500 queries) ...")
    ablation_df = run_ablation_study(df, config=cfg, n_queries=500)
    ablation_df.to_csv(cfg.reports_dir / "ablation_results.csv", index=False)
    plot_ablation_comparison(ablation_df, cfg.figures_dir / "ablation_comparison.png")

    print("[4/4] Done! Summary tables:\n")
    print("=== K-Means Diagnostics ===")
    print(k_df.to_string(index=False))
    print("\n=== Offline Ablation Study ===")
    print(ablation_df.to_string(index=False))


if __name__ == "__main__":
    main()
