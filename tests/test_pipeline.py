"""Unit tests for the Board Game Recommendation System pipeline."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.clustering import build_cluster_profiles, fit_elite_seeded_kmeans
from src.config import PipelineConfig
from src.features import build_feature_matrix
from src.preprocessing import (
    build_scaled_numerical_matrix,
    clean_description,
    clean_general_text,
    clean_person_name,
    extract_vibes,
    parse_delimited_set,
)
from src.recommender import BoardGameRecommender


def _make_synthetic_df(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    mechanics_pool = [
        "Hand Management, Deck Building",
        "Worker Placement, Resource Management",
        "Dice Rolling, Take That",
        "Cooperative Game, Area Movement",
    ]
    cat_pool = [
        "['Fantasy', 'Card Game']",
        "['Economic', 'Strategy']",
        "['Party Game', 'Humor']",
        "['Adventure', 'Exploration']",
    ]
    desc_pool = [
        "<p>A heavy strategic optimization game where players plan and calculate every move.</p>",
        "<p>A cozy family party game full of laugh and casual fun for kids.</p>",
        "<p>Bluff, deceive, betray and steal in this chaotic hidden traitor game!</p>",
        "<p>An epic campaign narrative adventure exploring dungeons and fighting monsters.</p>",
    ]
    rows = []
    for i in range(n):
        grp = i % 4
        rows.append(
            {
                "ID": 1000 + i,
                "Name": f"Test Game {i}",
                "Year Published": int(2005 + (i % 18)),
                "Min Players": 2,
                "Max Players": 999 if i == 0 else int(4 + (i % 3)),
                "Play Time": 60000 if i == 0 else int(30 + grp * 30),
                "Min Age": 10 + grp * 2,
                "Users Rated": int(100 + i * 50),
                "Rating Average": float(6.5 + (i % 5) * 0.4),
                "BGG Rank": int(i + 1),
                "Complexity Average": float(1.5 + grp * 0.8),
                "Owned Users": int(200 + i * 70),
                "Mechanics": mechanics_pool[grp],
                "Domains": "Strategy Games" if grp in {0, 1} else "Family Games",
                "description": desc_pool[grp],
                "boardgamecategory": cat_pool[grp],
                "boardgamefamily": f"['Series: Group {grp}']",
                "boardgamedesigner": f"['Jane Doe {grp}']",
                "boardgameartist": f"['John Smith {grp}']",
                "boardgamepublisher": "['Test Pub']",
            }
        )
    df = pd.DataFrame(rows)
    df["Mechanics_Set"] = df["Mechanics"].apply(parse_delimited_set)
    df["Category_Set"] = df["boardgamecategory"].apply(parse_delimited_set)
    df["Family_Set"] = df["boardgamefamily"].apply(parse_delimited_set)
    df["Mechanics_Clean"] = df["Mechanics"].apply(clean_general_text)
    df["Domains_Clean"] = df["Domains"].apply(clean_general_text)
    df["Category_Clean"] = df["boardgamecategory"].apply(clean_general_text)
    df["Designer_Clean"] = df["boardgamedesigner"].apply(clean_person_name)
    df["Artist_Clean"] = df["boardgameartist"].apply(clean_person_name)
    df["Desc_Clean"] = df["description"].apply(clean_description)
    cfg = PipelineConfig()
    df["Vibe_Tags"] = df["Desc_Clean"].apply(lambda t: extract_vibes(t, cfg.vibe_patterns))
    df["metadata_soup"] = (
        df["Mechanics_Clean"]
        + " "
        + df["Domains_Clean"]
        + " "
        + df["Category_Clean"]
        + " "
        + df["Designer_Clean"]
        + " "
        + df["Vibe_Tags"]
    )
    df["Rank_Bonus"] = np.linspace(1.0, 0.0, n)
    df["Complexity_Clean"] = df["Complexity Average"]
    return df


class TestPreprocessing(unittest.TestCase):
    def test_clean_person_name(self) -> None:
        raw = "['Rob Daviau (Uncredited)', 'Matt Leacock (II)', 'A. B. Smith-Jones']"
        cleaned = clean_person_name(raw)
        self.assertIn("rob_daviau", cleaned)
        self.assertIn("matt_leacock", cleaned)
        self.assertIn("a_b_smithjones", cleaned)

    def test_extract_vibes(self) -> None:
        cfg = PipelineConfig()
        text = "bluff deceive betray steal chaos hidden traitor"
        vibes = extract_vibes(text, cfg.vibe_patterns)
        self.assertEqual(vibes.count("vibechaos"), 3)

    def test_outlier_safe_scaling_preserves_spread(self) -> None:
        df = _make_synthetic_df(150)
        cfg = PipelineConfig()
        raw_scaled = build_scaled_numerical_matrix(df, config=cfg, handle_outliers=False)
        safe_scaled = build_scaled_numerical_matrix(df, config=cfg, handle_outliers=True)
        # Play Time is index 0: raw MinMax crushes normal games (<0.01), outlier-safe preserves spread
        self.assertLess(float(np.median(raw_scaled[1:, 0])), 0.02)
        self.assertGreater(float(np.median(safe_scaled[1:, 0])), 0.40)


class TestRecommenderPipeline(unittest.TestCase):
    def test_end_to_end_synthetic_pipeline(self) -> None:
        df = _make_synthetic_df(40)
        cfg = PipelineConfig(svd_components=12, n_clusters=4, meta_min_df=1, desc_min_df=1)

        artifacts = build_feature_matrix(df, config=cfg)
        self.assertEqual(artifacts.final_matrix.shape[0], len(df))
        # Vectors should be L2-normalized
        norms = np.linalg.norm(artifacts.final_matrix, axis=1)
        np.testing.assert_allclose(norms, np.ones(len(df)), atol=1e-4)

        labels, _ = fit_elite_seeded_kmeans(df, artifacts.final_matrix, config=cfg)
        df["cluster_id"] = labels
        profiles = build_cluster_profiles(df)
        self.assertEqual(len(profiles), 4)

        rec = BoardGameRecommender(df, artifacts.final_matrix, config=cfg)
        results, matched, suggestions = rec.recommend("test game 0", top_n=5, use_mmr=True)
        self.assertEqual(matched, "Test Game 0")
        self.assertEqual(suggestions, [])
        self.assertEqual(len(results), 5)
        self.assertNotIn("Test Game 0", results["Name"].tolist())
        self.assertIn("Explanation", results.columns)

    def test_fuzzy_suggestions_on_typo(self) -> None:
        df = _make_synthetic_df(20)
        cfg = PipelineConfig(svd_components=8, n_clusters=4, meta_min_df=1, desc_min_df=1)
        artifacts = build_feature_matrix(df, config=cfg)
        df["cluster_id"] = 0
        rec = BoardGameRecommender(df, artifacts.final_matrix, config=cfg)

        results, matched, suggestions = rec.recommend("Test Gam 5")
        self.assertTrue(results.empty)
        self.assertIsNone(matched)
        self.assertGreater(len(suggestions), 0)


if __name__ == "__main__":
    unittest.main()
