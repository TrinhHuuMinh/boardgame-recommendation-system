"""Command-line interface for querying the Board Game Recommendation System."""

from __future__ import annotations

import argparse
from typing import Optional

from src.config import PipelineConfig
from src.recommender import BoardGameRecommender


def _run_query(
    recommender: BoardGameRecommender,
    game_name: str,
    top_n: int,
    alpha: Optional[float],
    gamma: Optional[float],
    use_mmr: bool,
    min_players: Optional[int],
    max_play_time: Optional[int],
    max_complexity: Optional[float],
) -> None:
    recs, matched, suggestions = recommender.recommend(
        game_name,
        top_n=top_n,
        alpha=alpha,
        gamma=gamma,
        use_mmr=use_mmr,
        min_players=min_players,
        max_play_time=max_play_time,
        max_complexity=max_complexity,
    )
    if matched is None:
        print(f"\n[!] Game '{game_name}' not found.")
        if suggestions:
            print("    Did you mean:")
            for s in suggestions:
                print(f"      - {s}")
        return

    if recs.empty:
        print(f"\n[!] No candidates matched your filters for '{matched}'.")
        return

    idx, _ = recommender.resolve_game_index(matched)
    row = recommender.df.iloc[idx]
    persona = recommender.cluster_personas.get(int(row["cluster_id"]), f"Cluster {row['cluster_id']}")

    print(f"\nTarget Game: {matched} ({int(row['Year Published'])})")
    print(
        f"Profile    : Weight={row['Complexity_Clean']:.2f}/5 | "
        f"Players={int(row['Min Players'])}-{int(row['Max Players'])} | "
        f"Play Time={int(row['Play Time'])}m | Segment=C{int(row['cluster_id'])} ({persona})"
    )
    print("-" * 110)
    display_cols = [
        "Name",
        "Year",
        "Rating",
        "Complexity",
        "Cosine Sim",
        "Match Score",
        "Explanation",
    ]
    print(recs[display_cols].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Board Game Recommendation CLI")
    parser.add_argument("--game", type=str, default=None, help="Game title to query (omit for interactive mode)")
    parser.add_argument("--top-n", type=int, default=10, help="Number of recommendations")
    parser.add_argument("--alpha", type=float, default=None, help="BGG Rank bonus weight")
    parser.add_argument("--gamma", type=float, default=None, help="Complexity gap penalty weight")
    parser.add_argument("--no-mmr", action="store_true", help="Disable MMR diversity re-ranking")
    parser.add_argument("--players", type=int, default=None, help="Filter games supporting this player count")
    parser.add_argument("--max-time", type=int, default=None, help="Maximum play time in minutes")
    parser.add_argument("--max-complexity", type=float, default=None, help="Maximum complexity (1-5)")
    args = parser.parse_args()

    cfg = PipelineConfig()
    recommender = BoardGameRecommender.load(cfg.artifacts_dir)

    if args.game:
        _run_query(
            recommender,
            args.game,
            args.top_n,
            args.alpha,
            args.gamma,
            not args.no_mmr,
            args.players,
            args.max_time,
            args.max_complexity,
        )
        return

    print("=== Board Game Recommender CLI (type 'exit' to quit) ===")
    while True:
        user_input = input("\nEnter a board game you like: ").strip()
        if user_input.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        if not user_input:
            continue
        _run_query(
            recommender,
            user_input,
            args.top_n,
            args.alpha,
            args.gamma,
            not args.no_mmr,
            args.players,
            args.max_time,
            args.max_complexity,
        )


if __name__ == "__main__":
    main()
