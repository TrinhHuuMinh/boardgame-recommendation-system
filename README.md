# 🎲 Hybrid Board Game Recommendation System

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)
![Dataset](https://img.shields.io/badge/BGG%20Dataset-20%2C343%20Games-2563EB)
![Latency](https://img.shields.io/badge/Query%20Latency-5.7ms-059669)
[![CI](https://github.com/TrinhHuuMinh/boardgame-recommendation-system/actions/workflows/ci.yml/badge.svg)](https://github.com/TrinhHuuMinh/boardgame-recommendation-system/actions/workflows/ci.yml)

A production-structured **Hybrid Content-Based Board Game Recommendation System** built on **20,343 BoardGameGeek (BGG)** titles. It combines **Pareto-filtered metadata TF-IDF**, **free-text description TF-IDF**, **outlier-safe numerical gameplay features**, **TruncatedSVD compression**, **Elite-seeded K-Means segmentation**, and **business-aware re-ranking** (BGG Rank leverage, Complexity-Gap Penalty, MMR Diversity, and human-readable explanations).

---

## Architecture

```mermaid
flowchart LR
    A["BGG Enriched Dataset<br/>(20,343 games × 20 cols)"] --> B["Preprocessing & Vibe Extraction<br/>(HTML strip, Designer tokens, 4 Vibes)"]
    B --> C1["Metadata TF-IDF<br/>+ Pareto 80% Pruning (442 terms)"]
    B --> C2["Description TF-IDF<br/>(1-2 n-grams, 3,000 terms)"]
    B --> C3["Outlier-Safe Numericals<br/>(p99 Clip + log1p + MinMax)"]
    C1 & C2 & C3 --> D["L2-Balanced Block Fusion<br/>(0.55 Meta / 0.25 Desc / 0.20 Num)"]
    D --> E["TruncatedSVD (250 dims)<br/>+ L2 Normalization"]
    E --> F["Elite-Seeded K-Means (K=8)<br/>(Top 20% Established Games)"]
    E & F --> G["Hybrid Scoring & Re-Ranking<br/>Cosine + Rank Bonus + Complexity Penalty + MMR"]
    G --> H["Top-N Recommendations<br/>+ Explainability (~5.7 ms/query)"]
```

---

## Key Engineering Highlights

1. **Outlier-Safe Numerical Scaling:** In BGG data, `Play Time` reaches **60,000 min** (median: 45 min) and `Max Players` reaches **999** (median: 4). Raw `MinMaxScaler` compresses 99% of normal games near `0.00`. Applying **99th-percentile clipping + `log1p`** before scaling restores meaningful gameplay spread.
2. **L2-Balanced Multi-Modal Fusion:** Each feature block (structured metadata, free-text description, numerical attributes) is L2-normalized independently before weighted concatenation (`0.55 / 0.25 / 0.20`), preventing dense numerical columns from dominating sparse text vectors prior to SVD.
3. **Elite-Seeded K-Means (`K=8`):** Cluster centroids are first fitted on the top 20% most established games (`Age × log10(Users Rated + 1) × Rating Average`) before assigning the full 20k+ catalog, preventing sparsely rated titles from skewing canonical board game segments.
4. **Global Retrieval with Soft Cluster Boost (vs. Hard Cluster Filtering):** Searching globally across L2-normalized `float32` vectors eliminates boundary misses between adjacent clusters while keeping inference at **~5.7 ms/query**.
5. **Business-Aware Re-Ranking & Explainability:** Combines BGG Rank leverage (`alpha`), a Complexity-Gap Penalty (`gamma` when `|ΔComplexity| > 1.0`), and **Maximal Marginal Relevance (MMR)** to avoid redundant expansion lists—returning human-readable reasons for every recommendation.

---

## Offline Evaluation & Ablation Study

Evaluated on a reproducible stratified sample of **500 query games** (`Users Rated >= 100`). To avoid data leakage, **`boardgamefamily` was completely excluded from all model features** and used strictly as a **held-out proxy ground truth** (`Held-out Family Hit@10`).

| Model Variant | Mechanics Jaccard@10 ↑ | Category Overlap@10 ↑ | Held-out Family Hit@10 ↑ | Complexity MAE@10 ↓ | Intra-List Diversity@10 ↑ | Catalog Coverage (%) ↑ | Latency (ms/query) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline (TF-IDF Cosine)** | **0.5851** | **0.7737** | 0.7009 | 0.5354 | 0.3564 | **20.00%** | **1.80** |
| **2. v1 Prototype (Hard-Cluster SVD)** | 0.4423 | 0.7035 | 0.7055 | **0.4129** | **0.3610** | 15.99% | 4.46 |
| **3. v2 Hybrid SVD (Balanced + Global)** | 0.4991 | 0.7433 | **0.7489** | 0.4426 | 0.3063 | 18.32% | 4.68 |
| **4. v3 Final (Hybrid SVD + MMR)** | 0.4985 | 0.7439 | **0.7489** | 0.4420 | 0.3162 | 18.54% | 5.72 |

**Key Takeaways:**
- **+6.8% relative improvement** in `Held-out Family Hit@10` (`0.7009 → 0.7489`) and **-17.4% lower `Complexity MAE@10`** (`0.5354 → 0.4420`) compared to the TF-IDF baseline.
- Replacing hard cluster filtering (`v1`) with balanced global retrieval (`v2/v3`) boosted `Mechanics Jaccard@10` by **+12.7%**, `Held-out Family Hit@10` by **+6.2%**, and `Catalog Coverage` by **+2.55 pp**.
- Adding **MMR (`v3`)** improves diversity (`0.3063 → 0.3162`) and coverage (`18.32% → 18.54%`) with zero loss in held-out relevance.

![Offline Ablation Study](reports/figures/ablation_comparison.png)

---

## Discovered Board Game Segments (`K = 8`)

| Cluster | Segment Persona | Games | Share | Avg Weight | Median Time | Exemplar Titles |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **0** | Wargame / Modern Warfare | 1,799 | 8.8% | 2.82 | 120m | Twilight Struggle, Risk, Diplomacy |
| **1** | Card Game / Party Game | 5,541 | 27.2% | 1.62 | 30m | 7 Wonders, Dominion, Ticket to Ride |
| **2** | Children's / Action & Dexterity | 1,378 | 6.8% | 1.18 | 20m | The Game of Life, PitchCar, Battleship |
| **3** | Abstract Strategy / Card Game | 1,365 | 6.7% | 1.93 | 30m | Azul, Patchwork, Hive |
| **4** | Wargame / WWII Tactical | 407 | 2.0% | 2.91 | 180m | Memoir '44, Wings of War, Advanced Squad Leader |
| **5** | Economic / City Building | 3,383 | 16.6% | 2.42 | 60m | Carcassonne, Catan, Terraforming Mars |
| **6** | Wargame / WWII Operational | 1,097 | 5.4% | 2.92 | 180m | Axis & Allies, Combat Commander: Europe |
| **7** | Dice / Fantasy & Thematic | 5,373 | 26.4% | 1.95 | 45m | Pandemic, King of Tokyo, Gloomhaven |

<details>
<summary><b>View Diagnostic Charts (2D Cluster Map, SVD Variance Curve, K Selection)</b></summary>

![Cluster Map](reports/figures/cluster_map.png)
![SVD Variance](reports/figures/svd_explained_variance.png)
![K Selection](reports/figures/k_selection.png)

</details>

---

## Sample CLI Output

```bash
python -m scripts.recommend_cli --game "Here to Slay" --top-n 5
```

```text
Target Game: Here to Slay (2020)
Profile    : Weight=1.63/5 | Players=2-6 | Play Time=90m | Segment=C7 (Dice / Fantasy)
--------------------------------------------------------------------------------------------------------------
                     Name  Year  Rating  Complexity  Cosine Sim  Match Score  Explanation
        Monster Slaughter  2018    7.40        2.14      0.7490       0.9650  Shared mechanics: Action Points, Dice Rolling | Similar weight (Δ=0.51) | Same segment (Dice / Fantasy)
Talisman: Legendary Tales  2018    6.49        1.25      0.7144       0.8822  Shared mechanics: Variable Player Powers | Shared theme: Fantasy | Very close weight (Δ=0.38) | Same segment (Dice / Fantasy)
            Fireteam Zero  2015    7.53        2.76      0.6817       0.8659  Shared mechanics: Dice Rolling, Variable Player Powers | Shared theme: Fantasy, Fighting | Same segment (Dice / Fantasy)
Thunderstone: Dragonspire  2011    7.34        2.71      0.6890       0.8442  Shared mechanics: Hand Management | Shared theme: Card Game, Fantasy
             Dungeon Roll  2013    6.12        1.33      0.6509       0.8326  Shared mechanics: Dice Rolling, Hand Management | Shared theme: Dice, Fantasy | Very close weight (Δ=0.30) | Same segment (Dice / Fantasy)
```

---

## Quickstart

```bash
# 1. Clone repository & install dependencies
git clone https://github.com/TrinhHuuMinh/boardgame-recommendation-system.git
cd boardgame-recommendation-system
pip install -r requirements.txt

# 2. Train pipeline & export artifacts (~20s)
python -m scripts.train

# 3. Run offline ablation benchmark & regenerate charts (~60s)
python -m scripts.evaluate

# 4. Query recommendations via CLI (supports filters & fuzzy typo suggestions)
python -m scripts.recommend_cli --game "Gloomhaven" --top-n 10 --players 2 --max-time 120
python -m scripts.recommend_cli  # Interactive mode

# 5. Run unit tests
python -m unittest discover -s tests -v
```

---

## Project Structure

```text
├── data/
│   └── bgg_dataset_enriched.csv      # 20,343 enriched BGG board games
├── src/
│   ├── config.py                     # Centralized hyperparameters & paths
│   ├── preprocessing.py              # Text/name cleaning, vibe extraction, outlier-safe scaling
│   ├── features.py                   # Pareto TF-IDF, description TF-IDF, balanced fusion, TruncatedSVD
│   ├── clustering.py                 # Elite-seeded K-Means & automated cluster profiling
│   ├── recommender.py                # Hybrid scoring, complexity penalty, MMR diversity, explainability
│   └── evaluation.py                 # Offline metrics & 4-model ablation benchmark
├── scripts/
│   ├── train.py                      # End-to-end training & joblib artifact export
│   ├── evaluate.py                   # Ablation study, K diagnostics & chart generation
│   └── recommend_cli.py              # Single-query & interactive CLI
├── reports/
│   ├── ablation_results.csv          # Benchmark metrics table
│   ├── cluster_profiles.csv          # 8 discovered board game segments
│   ├── k_selection.csv               # Inertia & cosine silhouette diagnostics
│   └── figures/                      # Portfolio-ready diagnostic & ablation charts
├── tests/
│   └── test_pipeline.py              # Unit tests for preprocessing, scaling, clustering & recommender
├── .github/workflows/ci.yml          # GitHub Actions automated test workflow
├── pyproject.toml
└── requirements.txt
```

---

## Roadmap
- [ ] Interactive **Streamlit** web app with UMAP explorer & natural-language query sliders
- [ ] **Sentence-Transformers + FAISS** dense semantic retrieval comparison
- [ ] **FastAPI** inference service + Docker containerization
