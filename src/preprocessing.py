"""Data loading, text cleaning, vibe extraction, and outlier-safe preprocessing."""

from __future__ import annotations

import ast
import html
import re
from pathlib import Path
from typing import Dict, Iterable, List, Set

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.config import PipelineConfig


_TEXT_COLS = [
    "Mechanics",
    "Domains",
    "description",
    "boardgamecategory",
    "boardgameartist",
    "boardgamedesigner",
]

_INT_COLS = [
    "Year Published",
    "Min Players",
    "Max Players",
    "Play Time",
    "Owned Users",
]


def clean_general_text(text: str) -> str:
    """Normalize categorical/mechanics strings into space-separated tokens."""
    text = str(text).lower()
    text = re.sub(r"[\[\]']", "", text)
    text = re.sub(r"games\b", "game", text)
    text = re.sub(r"[/,\-:_]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_person_name(text: str) -> str:
    """Normalize designer/artist names into single underscore-joined tokens."""
    text = str(text)
    if not text or text.lower() == "nan":
        return ""
    text = re.sub(r"\(uncredited\)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[\[\]'\"]", "", text)
    names = text.split(",")
    cleaned_names: List[str] = []
    for name in names:
        n = re.sub(r"\([IVXLCDM]+\)", "", name)
        n = re.sub(r"[.\'\-]", "", n.lower())
        parts = n.strip().split()
        if parts:
            cleaned_names.append("_".join(parts))
    return " ".join(cleaned_names)


def clean_description(text: str) -> str:
    """Decode HTML entities, strip tags, and lowercase free-text descriptions."""
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def extract_vibes(
    text: str,
    vibe_patterns: Dict[str, str],
    min_matches: int = 3,
    repeat_boost: int = 3,
) -> str:
    """Extract high-signal thematic vibe tags when keyword density exceeds threshold."""
    tags: List[str] = []
    for vibe_name, pattern in vibe_patterns.items():
        if len(re.findall(pattern, text)) >= min_matches:
            tags.extend([vibe_name] * repeat_boost)
    return " ".join(tags)


def parse_delimited_set(value: object) -> Set[str]:
    """Parse either Python-list strings or comma-separated strings into a clean set."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return set()
    raw = str(value).strip()
    if not raw:
        return set()
    if raw.startswith("[") and raw.endswith("]"):
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, Iterable):
                return {str(item).strip() for item in parsed if str(item).strip()}
        except (ValueError, SyntaxError):
            pass
    return {part.strip() for part in raw.split(",") if part.strip()}


def load_and_preprocess(
    data_path: Path | None = None,
    config: PipelineConfig | None = None,
) -> pd.DataFrame:
    """Load the enriched BGG dataset and produce cleaned text, metadata, and rank features.

    Note: ``boardgamefamily`` is intentionally excluded from model features and retained
    only as ``Family_Set`` for leak-free offline evaluation.
    """
    cfg = config or PipelineConfig()
    path = Path(data_path) if data_path is not None else cfg.data_path
    df = pd.read_csv(path)

    # Preserve held-out evaluation sets before dropping/cleaning
    df["Mechanics_Set"] = df["Mechanics"].apply(parse_delimited_set)
    df["Category_Set"] = df["boardgamecategory"].apply(parse_delimited_set)
    df["Family_Set"] = (
        df["boardgamefamily"].apply(parse_delimited_set)
        if "boardgamefamily" in df.columns
        else [set() for _ in range(len(df))]
    )

    # Drop noisy columns not used in feature soup
    df = df.drop(columns=["boardgamefamily", "boardgamepublisher"], errors="ignore")

    # Rescue numerical nulls
    df["Year Published"] = df["Year Published"].fillna(df["Year Published"].median())
    df["Owned Users"] = df["Owned Users"].fillna(0)
    for col in _INT_COLS:
        df[col] = df[col].astype("int64")

    # Fill text nulls
    for col in _TEXT_COLS:
        df[col] = df[col].fillna("")

    # Clean structured text & people tokens
    df["Mechanics_Clean"] = df["Mechanics"].apply(clean_general_text)
    df["Domains_Clean"] = df["Domains"].apply(clean_general_text)
    df["Category_Clean"] = df["boardgamecategory"].apply(clean_general_text)
    df["Designer_Clean"] = df["boardgamedesigner"].apply(clean_person_name)
    df["Artist_Clean"] = df["boardgameartist"].apply(clean_person_name)

    # Clean description & extract vibes
    df["Desc_Clean"] = df["description"].apply(clean_description)
    df["Vibe_Tags"] = df["Desc_Clean"].apply(
        lambda t: extract_vibes(t, cfg.vibe_patterns)
    )

    # Metadata soup (structured gameplay + creator + vibe signals)
    df["metadata_soup"] = (
        df["Mechanics_Clean"]
        + " "
        + df["Domains_Clean"]
        + " "
        + df["Category_Clean"]
        + " "
        + df["Designer_Clean"]
        + " "
        + df["Artist_Clean"]
        + " "
        + df["Vibe_Tags"]
    ).str.strip()

    # Clean BGG Rank and compute normalized rank bonus in [0, 1]
    rank_clean = df["BGG Rank"].replace(0, np.nan)
    max_rank = float(rank_clean.max())
    df["BGG Rank_Clean"] = rank_clean.fillna(max_rank + 1000.0)
    rank_scaler = MinMaxScaler()
    df["Rank_Normalized"] = rank_scaler.fit_transform(df[["BGG Rank_Clean"]]).ravel()
    df["Rank_Bonus"] = 1.0 - df["Rank_Normalized"]

    # Clean complexity (0 represents unrated complexity on BGG; keep raw for display)
    valid_complexity_median = float(
        df.loc[df["Complexity Average"] > 0, "Complexity Average"].median()
    )
    df["Complexity_Clean"] = df["Complexity Average"].replace(
        0.0, valid_complexity_median
    )

    return df.reset_index(drop=True)


def build_scaled_numerical_matrix(
    df: pd.DataFrame,
    config: PipelineConfig | None = None,
    handle_outliers: bool = True,
) -> np.ndarray:
    """Scale physical/numerical gameplay attributes with optional outlier protection.

    When ``handle_outliers=True``, extreme right-skewed columns (``Play Time``,
    ``Max Players``) are clipped at the configured upper quantile and log1p-transformed
    prior to Min-Max scaling so normal games are not compressed near zero.
    """
    cfg = config or PipelineConfig()
    num_df = df[list(cfg.numerical_cols)].copy().astype(float)

    if handle_outliers:
        if "Complexity_Clean" in df.columns and "Complexity Average" in num_df.columns:
            num_df["Complexity Average"] = df["Complexity_Clean"].astype(float)
        for col in cfg.log_scale_cols:
            if col in num_df.columns:
                upper = float(num_df[col].quantile(cfg.clip_upper_quantile))
                num_df[col] = np.log1p(np.clip(num_df[col].to_numpy(), 0.0, upper))

    scaler = MinMaxScaler()
    return scaler.fit_transform(num_df)
