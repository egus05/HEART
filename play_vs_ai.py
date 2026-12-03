"""Interactive browser play against any trained HEART submission (`entry.bin`).

Usage (from repository root):
    python play_vs_ai.py
    python play_vs_ai.py --seats my-opd-long my-looped-opd hyunwoo-jung --port 8080
    python play_vs_ai.py --seats my-opd-long --human-seat 0 --seed 42
    python play_vs_ai.py --list

Or directly via `python -m heart`:
    python -m heart --seat "play_vs_ai:make_seat(my-opd-long)"
"""

from __future__ import annotations

import argparse
import functools
import threading
from pathlib import Path

import jax
import jax.numpy as jnp

import heart
from heart.cards import HAND_SIZE, NUM_PLAYERS
from heart.classic import PASS, ClassicState
from heart.contest import _seat_observation
from heart.play import (
    RULE_TIERS,
    HumanGame,
    SeatPolicy,
    load_seat_policy,
    serve,
    warm_up,
)

REPO_ROOT = Path(__file__).resolve().parent
SUBMISSIONS_DIR = REPO_ROOT / "submissions"


def _resolve_entry_path(name_or_path: str) -> Path:
    candidate = Path(name_or_path)
    if candidate.is_file():
        return candidate
    if (candidate / "entry.bin").is_file():
        return candidate / "entry.bin"
    sub_bin = SUBMISSIONS_DIR / name_or_path / "entry.bin"
    if sub_bin.is_file():
        return sub_bin
    raise FileNotFoundError(
        f"Submission not found: '{name_or_path}'. "
        f"Available submissions: {', '.join(list_submissions())}"
    )


def list_submissions() -> list[str]:
    if not SUBMISSIONS_DIR.exists():
        return []
    return sorted(
        p.name for p in SUBMISSIONS_DIR.iterdir() if p.is_dir() and (p / "entry.bin").is_file()
    )


@functools.cache
def make_seat(name_or_path: str = "my-opd-long") -> SeatPolicy:
    """Load a serialized `entry.bin` submission as a `heart.play` SeatPolicy."""
    entry_path = _resolve_entry_path(name_or_path)
    sub = heart.load_submission(entry_path.read_bytes(), entry_path.parent.name)

    @jax.jit
    def choose_action(state: ClassicState, player: jax.Array):
        hand_slots = jnp.nonzero(
            state.game.hands[player], size=HAND_SIZE, fill_value=-1
        )[0].astype(jnp.int8)
        obs = _seat_observation(state, player, hand_slots, hand_slots)
        obs_batch = jax.tree.map(lambda x: x[None, ...], obs)
        pass_logits, play_logits = sub.call(obs_batch)
        pass_idx = jnp.argmax(
            jnp.where(obs.pass_action_mask, pass_logits[0], -1e9), axis=-1
        ).astype(jnp.int32)
        slot_idx = jnp.argmax(
            jnp.where(obs.play_action_mask, play_logits[0], -1e9), axis=-1
        ).astype(jnp.int32)
        card_id = hand_slots[slot_idx].astype(jnp.int32)
        return jnp.where(state.phase == PASS, pass_idx, card_id)

    def policy(state: ClassicState, player: int, key: jax.Array) -> int:
        del key
        return int(choose_action(state, jnp.asarray(player, dtype=jnp.int32)))

    return policy


def resolve_seat(spec: str) -> SeatPolicy:
    if spec in RULE_TIERS:
        return load_seat_policy(spec)
    if ":" in spec:
        return load_seat_policy(spec)
    return make_seat(spec)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Play HEART in your browser against trained RL agents."
    )
    parser.add_argument(
        "--seats",
        nargs="+",
        default=["my-opd-long"],
        help="1 or 3 opponent specs (submission name, entry.bin path, or easy|medium|hard). "
        "Default: my-opd-long (3 copies).",
    )
    parser.add_argument("--human-seat", type=int, default=0, choices=[0, 1, 2, 3])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all available trained submissions in submissions/ and exit.",
    )
    args = parser.parse_args(argv)

    if args.list:
        print("Available submissions:")
        for name in list_submissions():
            print(f"  - {name}")
        return

    others = [s for s in range(NUM_PLAYERS) if s != args.human_seat]
    specs = args.seats
    if len(specs) == 1:
        specs = specs * len(others)
    if len(specs) != len(others):
        raise SystemExit(f"--seats expects 1 or {len(others)} values, got {len(specs)}")

    print("Loading and JIT-compiling AI seats (first compile takes a few seconds)...")
    seats = {seat: resolve_seat(spec) for seat, spec in zip(others, specs)}
    warm_up(seats, human_seat=args.human_seat, seed=args.seed)
    game = HumanGame(seats=seats, human_seat=args.human_seat, seed=args.seed)
    server = serve(game, args.host, args.port)

    print(f"\n  HEART Interactive Table: http://{args.host}:{server.server_address[1]}")
    print("  Human Seat: P" + str(args.human_seat))
    print("  AI Seats:   " + ", ".join(f"P{seat}={spec}" for seat, spec in zip(others, specs)))
    print("  Press Ctrl+C to stop.\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
