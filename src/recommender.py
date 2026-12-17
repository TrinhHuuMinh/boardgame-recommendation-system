"""Hybrid Board Game Recommender with complexity penalty, MMR diversity, and explainability."""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from src.config import PipelineConfig


class BoardGameRecommender:
    """Production-ready hybrid content-based board game recommender."""

    def __init__(
        self,
        df: pd.DataFrame,
        vectors: np.ndarray,
        config: Optional[PipelineConfig] = None,
        cluster_personas: Optional[Dict[int, str]] = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.config = config or PipelineConfig()
        self.cluster_personas = cluster_personas or {}

        # Precompute fast lookup maps
        self._name_lower = self.df["Name"].astype(str).str.lower().tolist()
        self._name_to_idx: Dict[str, int] = {}
        for idx, name in enumerate(self._name_lower):
            # If duplicate names exist, prefer the higher-rated / more-popular entry
            if name not in self._name_to_idx:
                self._name_to_idx[name] = idx
            else:
                prev_idx = self._name_to_idx[name]
                if self.df.at[idx, "Users Rated"] > self.df.at[prev_idx, "Users Rated"]:
                    self._name_to_idx[name] = idx

        self._complexities = self.df["Complexity_Clean"].to_numpy(dtype=np.float32)
        self._rank_bonus = self.df["Rank_Bonus"].to_numpy(dtype=np.float32)
        self._clusters = (
            self.df["cluster_id"].to_numpy(dtype=np.int32)
            if "cluster_id" in self.df.columns
            else np.zeros(len(self.df), dtype=np.int32)
        )

    def resolve_game_index(self, game_name: str) -> Tuple[Optional[int], List[str]]:
        """Resolve a game title by exact match, or return fuzzy suggestions if not found."""
        query = game_name.strip().lower()
        if query in self._name_to_idx:
            return self._name_to_idx[query], []

        # Substring matches first (prioritized by popularity), then difflib fuzzy matches
        substr_mask = self.df["Name"].str.lower().str.contains(query, regex=False, na=False)
        substr_hits = (
            self.df.loc[substr_mask]
            .sort_values("Users Rated", ascending=False)["Name"]
            .head(5)
            .tolist()
        )
        if substr_hits:
            return None, substr_hits

        close = difflib.get_close_matches(query, list(self._name_to_idx.keys()), n=5, cutoff=0.6)
        suggestions = [self.df.at[self._name_to_idx[c], "Name"] for c in close]
        return None, suggestions

    def _apply_mmr(
        self,
        candidate_indices: np.ndarray,
        candidate_scores: np.ndarray,
        top_n: int,
        mmr_lambda: float,
    ) -> np.ndarray:
        """Select diverse top-N candidates via Maximal Marginal Relevance (MMR)."""
        if len(candidate_indices) <= top_n:
            return candidate_indices

        # Normalize relevance scores to [0, 1] for balanced trade-off with cosine similarity
        s_min, s_max = float(candidate_scores.min()), float(candidate_scores.max())
        norm_scores = (
            (candidate_scores - s_min) / (s_max - s_min + 1e-8)
            if s_max > s_min
            else np.ones_like(candidate_scores)
        )

        cand_vecs = self.vectors[candidate_indices]
        selected_local: List[int] = [0]  # highest-scoring item first
        remaining = set(range(1, len(candidate_indices)))

        while len(selected_local) < top_n and remaining:
            selected_vecs = cand_vecs[selected_local]
            best_local = -1
            best_mmr = -1e9
            for loc in remaining:
                redundancy = float(np.max(selected_vecs @ cand_vecs[loc]))
                mmr_score = mmr_lambda * float(norm_scores[loc]) - (1.0 - mmr_lambda) * redundancy
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_local = loc
            selected_local.append(best_local)
            remaining.remove(best_local)

        return candidate_indices[selected_local]

    def _explain(self, target_idx: int, cand_idx: int) -> str:
        """Generate a concise human-readable explanation for why a game was recommended."""
        reasons: List[str] = []
        shared_mechs = sorted(
            self.df.at[target_idx, "Mechanics_Set"] & self.df.at[cand_idx, "Mechanics_Set"]
        )
        shared_cats = sorted(
            self.df.at[target_idx, "Category_Set"] & self.df.at[cand_idx, "Category_Set"]
        )

        if shared_mechs:
            reasons.append(f"Shared mechanics: {', '.join(shared_mechs[:2])}")
        if shared_cats:
            reasons.append(f"Shared theme: {', '.join(shared_cats[:2])}")

        delta_c = abs(float(self._complexities[target_idx] - self._complexities[cand_idx]))
        if delta_c <= 0.5:
            reasons.append(f"Very close weight (Δ={delta_c:.2f})")
        elif delta_c <= 1.0:
            reasons.append(f"Similar weight (Δ={delta_c:.2f})")

        if self._clusters[target_idx] == self._clusters[cand_idx]:
            persona = self.cluster_personas.get(
                int(self._clusters[cand_idx]), f"Cluster {self._clusters[cand_idx]}"
            )
            reasons.append(f"Same segment ({persona})")

        return " | ".join(reasons) if reasons else "High semantic & gameplay profile similarity"

    def recommend_by_index(
        self,
        target_idx: int,
        top_n: Optional[int] = None,
        alpha: Optional[float] = None,
        gamma: Optional[float] = None,
        hard_cluster_filter: bool = False,
        use_mmr: bool = True,
        mmr_lambda: Optional[float] = None,
        min_players: Optional[int] = None,
        max_play_time: Optional[int] = None,
        max_complexity: Optional[float] = None,
        include_explanations: bool = True,
    ) -> pd.DataFrame:
        """Return top-N recommended board games for a given dataframe index."""
        cfg = self.config
        n = top_n if top_n is not None else cfg.default_top_n
        a = alpha if alpha is not None else cfg.rank_alpha
        g = gamma if gamma is not None else cfg.complexity_gamma
        lam = mmr_lambda if mmr_lambda is not None else cfg.mmr_lambda

        # 1. Cosine similarity across all games (vectors are L2-normalized)
        sims = self.vectors @ self.vectors[target_idx]

        # 2. Candidate mask
        mask = np.ones(len(self.df), dtype=bool)
        mask[target_idx] = False
        if hard_cluster_filter:
            mask &= self._clusters == self._clusters[target_idx]
        if min_players is not None:
            mask &= (self.df["Min Players"].to_numpy() <= min_players) & (
                self.df["Max Players"].to_numpy() >= min_players
            )
        if max_play_time is not None:
            mask &= (self.df["Play Time"].to_numpy() > 0) & (
                self.df["Play Time"].to_numpy() <= max_play_time
            )
        if max_complexity is not None:
            mask &= self._complexities <= max_complexity

        valid_indices = np.flatnonzero(mask)
        if len(valid_indices) == 0:
            return pd.DataFrame()

        # 3. Hybrid scoring: similarity + rank leverage + complexity gap penalty + soft cluster boost
        cand_sims = sims[valid_indices]
        cand_bonus = self._rank_bonus[valid_indices]
        delta_c = np.abs(self._complexities[target_idx] - self._complexities[valid_indices])
        penalty = np.where(
            delta_c <= cfg.complexity_tolerance,
            1.0,
            np.maximum(0.1, 1.0 - g * (delta_c - cfg.complexity_tolerance)),
        )

        cluster_boost = (
            1.0
            if hard_cluster_filter
            else np.where(
                self._clusters[valid_indices] == self._clusters[target_idx],
                1.0 + cfg.cluster_soft_boost,
                1.0,
            )
        )

        final_scores = cand_sims * (1.0 + a * cand_bonus) * penalty * cluster_boost

        # 4. Shortlist top candidates (pool of 5*N for MMR, or top N directly)
        pool_size = min(len(valid_indices), max(n * 5, 50) if use_mmr else n)
        top_local = np.argpartition(final_scores, -pool_size)[-pool_size:]
        top_local = top_local[np.argsort(final_scores[top_local])[::-1]]

        pool_indices = valid_indices[top_local]
        pool_scores = final_scores[top_local]

        if use_mmr:
            chosen_indices = self._apply_mmr(pool_indices, pool_scores, n, lam)
        else:
            chosen_indices = pool_indices[:n]

        # Build output DataFrame
        score_lookup = {int(idx): float(sc) for idx, sc in zip(pool_indices, pool_scores)}
        penalty_lookup = {
            int(valid_indices[loc]): float(penalty[loc]) for loc in top_local
        }

        rows = []
        for idx in chosen_indices:
            i = int(idx)
            row = {
                "Index": i,
                "ID": int(self.df.at[i, "ID"]),
                "Name": self.df.at[i, "Name"],
                "Year": int(self.df.at[i, "Year Published"]),
                "Rating": round(float(self.df.at[i, "Rating Average"]), 2),
                "BGG Rank": int(self.df.at[i, "BGG Rank"]),
                "Complexity": round(float(self._complexities[i]), 2),
                "Play Time": int(self.df.at[i, "Play Time"]),
                "Cluster": int(self._clusters[i]),
                "Cosine Sim": round(float(sims[i]), 4),
                "Penalty": round(penalty_lookup[i], 2),
                "Match Score": round(score_lookup[i], 4),
            }
            if include_explanations:
                row["Explanation"] = self._explain(target_idx, i)
            rows.append(row)

        return pd.DataFrame(rows)

    def recommend(
        self,
        game_name: str,
        top_n: Optional[int] = None,
        **kwargs,
    ) -> Tuple[pd.DataFrame, Optional[str], List[str]]:
        """Recommend games by title. Returns ``(results_df, matched_name, suggestions)``."""
        idx, suggestions = self.resolve_game_index(game_name)
        if idx is None:
            return pd.DataFrame(), None, suggestions

        matched_name = str(self.df.at[idx, "Name"])
        recs = self.recommend_by_index(idx, top_n=top_n, **kwargs)
        return recs, matched_name, []

    def save(self, artifacts_dir: Path | None = None) -> None:
        """Persist database, vectors, and metadata to disk."""
        out_dir = Path(artifacts_dir) if artifacts_dir is not None else self.config.artifacts_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.df, out_dir / "boardgame_database.joblib", compress=3)
        joblib.dump(self.vectors, out_dir / "boardgame_vectors.joblib", compress=3)
        joblib.dump(
            {"config": self.config, "cluster_personas": self.cluster_personas},
            out_dir / "model_metadata.joblib",
        )

    @classmethod
    def load(cls, artifacts_dir: Path | None = None) -> "BoardGameRecommender":
        """Load persisted recommender artifacts from disk."""
        in_dir = Path(artifacts_dir) if artifacts_dir is not None else PipelineConfig().artifacts_dir
        df = joblib.load(in_dir / "boardgame_database.joblib")
        vectors = joblib.load(in_dir / "boardgame_vectors.joblib")
        meta = joblib.load(in_dir / "model_metadata.joblib")
        return cls(
            df=df,
            vectors=vectors,
            config=meta.get("config"),
            cluster_personas=meta.get("cluster_personas"),
        )
