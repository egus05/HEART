"""Run an official HEART league evaluation comparing all submissions and rule baselines."""

from __future__ import annotations

import argparse
from pathlib import Path

import heart
from train_v2 import make_rule_submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all submissions in a HEART league.")
    parser.add_argument("--lineups", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sub_root = Path("submissions")
    entries = []
    for sub_dir in sorted(p for p in sub_root.iterdir() if p.is_dir() and (p / "entry.bin").exists()):
        entry = heart.load_submission((sub_dir / "entry.bin").read_bytes(), sub_dir.name)
        print(
            f"  Loaded {entry.name:18s}: {entry.size_bytes:>9,} bytes, "
            f"{entry.flops_per_decision:>10,.0f} FLOPs"
        )
        entries.append(entry)

    for diff in ("hard", "medium", "easy"):
        entries.append(make_rule_submission(diff))

    print(
        f"\nRunning official league ({len(entries)} entries, "
        f"lineups={args.lineups}, rounds={args.rounds}, seed={args.seed})..."
    )
    standings = heart.run_league(
        entries, lineups=args.lineups, rounds=args.rounds, seed=args.seed
    )
    print(
        f"\n{'Rank':>4s} | {'Name':18s} | {'Penalty/Deal':>15s} | "
        f"{'Win %':>7s} | {'Last %':>7s} | {'Elo':>12s} | {'Matches':>7s}"
    )
    print("-" * 82)
    for st in standings:
        print(
            f"{st.rank:4d} | {st.name:18s} | "
            f"{st.points:6.3f} ± {st.stderr:5.3f} | "
            f"{st.win_rate*100:6.1f}% | "
            f"{st.last_rate*100:6.1f}% | "
            f"{st.elo:6.1f} ± {st.elo_stderr:4.1f} | "
            f"{st.matches:7d}"
        )


if __name__ == "__main__":
    main()
