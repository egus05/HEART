"""HEART (classic-v0) Slot-Equivariant BC + PPO + Self-Play Training & Exporter.

Pipeline:
1. Feature Engineering:
   - Seat-relative canonicalization (me=0, left=1, across=2, right=3)
   - 6-channel Card State Map (my hand, table, played, unseen, out-passed, received)
   - 4x4 Void status tracking across both completed tricks and the current trick
   - Progress, Q♠ tracking, match scores, and Moon-shot threat indicators
   - Per-slot equivariant card features (13 x 18) & pass-combo features (286 x 4)
2. Stage 1 — Behavioral Cloning (BC) Warm-Start (optional, `--bc-steps`):
   - Pre-trains the policy head via masked Cross-Entropy against expert heuristics
     (`rule-hard` + custom Moon-Shooting/Void heuristic) so PPO starts strong.
3. Stage 2 — Mixed-Opponent + Self-Play PPO (`--iterations`):
   - Parallel 4-seat rollout against a diverse opponent pool:
     (a) Built-in `rule-hard`
     (b) Custom JAX heuristic (opportunistic Moon-Shooter & aggressive void creator)
     (c) Self-Play snapshot (`opp_params`), periodically refreshed from the learner
   - Pure environment reward `r = -deal_score / 26.0`, `gamma = 1.0`, deal-boundary GAE.
4. Stage 3 — Portable Graph Export & Official League Evaluation (`--eval-league`):
   - Exports via `heart.save_submission` (`entry.bin`, `entry.toml`, `validation.json`)
   - Evaluates via `heart.run_league` against `rule-hard/medium/easy`, `custom-heuristic`,
     and any existing submission (e.g. `calmdown-zye`).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import heart
from heart.agents import make_rule_pass_policy, make_rule_policy
from heart.cards import (
    CARD_RANKS,
    CARD_SUITS,
    CLUBS,
    DIAMONDS,
    HAND_SIZE,
    HEART_MASK,
    HEARTS,
    NUM_CARDS,
    NUM_PLAYERS,
    NUM_SUITS,
    POINT_CARD_MASK,
    QUEEN_OF_SPADES,
    SPADES,
    TWO_OF_CLUBS,
)
from heart.classic import (
    NUM_PASS_ACTIONS,
    PASS,
    PASS_COMBINATIONS,
    PLAY,
    ClassicEnv,
    ClassicInfo,
    ClassicObservation,
    ClassicState,
    _empty_classic_info,
    observe_classic,
)
from heart.classic_single_agent import (
    ClassicSingleAgentObservation,
)


# ---------------------------------------------------------------------------
# 1. Custom JAX Heuristic Opponent (Moon-Shooting + Aggressive Void Control)
# ---------------------------------------------------------------------------


def custom_heuristic_pass(obs: ClassicObservation, key: jax.Array) -> jax.Array:
    """Aggressive pass policy: dumps Q♠/high spades/high hearts and creates voids."""
    hand_cards = jnp.nonzero(obs.game.hand, size=HAND_SIZE, fill_value=0)[0]
    ranks = CARD_RANKS[hand_cards].astype(jnp.float32)
    suits = CARD_SUITS[hand_cards]
    combos = PASS_COMBINATIONS.astype(jnp.int32)

    # Check if hand is a strong moon-shot candidate (many high cards + hearts)
    high_cards = jnp.sum(ranks >= 10.0)
    heart_cnt = jnp.sum(suits == HEARTS)
    moon_hand = (high_cards >= 6) & (heart_cnt >= 5)

    # Standard defensive card danger
    spade_cnt = jnp.sum(suits == SPADES)
    owns_qs = obs.game.hand[QUEEN_OF_SPADES]
    qs_exposed = owns_qs & (spade_cnt <= 4)

    danger = ranks * 1.2
    danger += jnp.where(hand_cards == QUEEN_OF_SPADES, jnp.where(qs_exposed, 65.0, -35.0), 0.0)
    danger += jnp.where((suits == SPADES) & (ranks >= 11), 28.0, 0.0)
    danger += jnp.where(suits == HEARTS, 4.0 + ranks * 0.6, 0.0)

    # Moon-shot mode prefers passing low non-heart trash instead of high cards
    moon_danger = (12.0 - ranks) * 1.5 + jnp.where(suits == HEARTS, -10.0, 0.0)
    card_score = jnp.where(moon_hand, moon_danger, danger)

    selected_suits = suits[combos]
    logits = jnp.sum(card_score[combos], axis=1)

    # Void creation bonus in diamonds/clubs (unless holding 2♣)
    suit_counts = jnp.bincount(suits, length=NUM_SUITS)
    selected_counts = jnp.stack(
        [jnp.sum(selected_suits == s, axis=1) for s in range(NUM_SUITS)], axis=1
    )
    creates_void = (suit_counts[None, :] > 0) & (selected_counts == suit_counts[None, :])
    logits += 18.0 * creates_void[:, DIAMONDS]
    logits += 14.0 * creates_void[:, CLUBS] * (~obs.game.hand[TWO_OF_CLUBS])

    # Keep low spade cover when holding Q/K/A spades in defensive mode
    needs_cover = (~moon_hand) & (owns_qs | jnp.any((suits == SPADES) & (ranks >= 11)))
    low_spades = jnp.sum((selected_suits == SPADES) & (CARD_RANKS[hand_cards][combos] <= 8), axis=1)
    logits -= jnp.where(needs_cover, 10.0 * low_spades, 0.0)

    logits += jax.random.uniform(key, (NUM_PASS_ACTIONS,), maxval=1e-3)
    masked = jnp.where(obs.pass_action_mask, logits, -jnp.inf)
    return jnp.argmax(masked).astype(jnp.int32)


def custom_heuristic_play(obs: ClassicObservation, key: jax.Array) -> jax.Array:
    """Tactical heuristic with opportunistic Moon-Shooting and aggressive off-suit dumping."""
    game = obs.game
    me = game.player.astype(jnp.int32)
    ranks = CARD_RANKS.astype(jnp.float32)
    cards = jnp.arange(NUM_CARDS)

    leading = game.trick_position == 0
    curr = game.current_trick
    safe_curr = jnp.clip(curr.astype(jnp.int32), 0, NUM_CARDS - 1)
    played = curr >= 0
    led_card = jnp.maximum(curr[0].astype(jnp.int32), 0)
    led_suit = CARD_SUITS[led_card]
    follows = CARD_SUITS == led_suit
    same_suit = played & (CARD_SUITS[safe_curr] == led_suit)
    curr_high = jnp.max(jnp.where(same_suit, CARD_RANKS[safe_curr], -1))

    can_follow = jnp.any(game.action_mask & follows)
    losing = follows & (CARD_RANKS < curr_high)
    winning = follows & (CARD_RANKS > curr_high)
    can_lose = jnp.any(game.action_mask & losing)
    table_pts = jnp.any(jnp.where(played, POINT_CARD_MASK[safe_curr], False))

    # Decide whether to attempt Shooting the Moon
    penalties = game.penalties.astype(jnp.float32)
    my_pts = penalties[me]
    other_pts = jnp.sum(penalties) - my_pts
    my_high_cnt = jnp.sum(game.hand & (CARD_RANKS >= 10))
    moon_attempt = (other_pts == 0.0) & (
        (my_pts >= 8.0) | ((game.trick_index <= 3) & (my_high_cnt >= 6))
    )

    # --- Defensive play scores ---
    # Lead: prefer low cards from short suits (or low spades to flush Q♠)
    suit_lens = jnp.array([jnp.sum(game.hand & (CARD_SUITS == s)) for s in range(NUM_SUITS)])
    card_suit_len = suit_lens[CARD_SUITS].astype(jnp.float32)
    queen_seen = jnp.any(game.trick_history == QUEEN_OF_SPADES) | jnp.any(curr == QUEEN_OF_SPADES)
    spade_flush = (~queen_seen) & (~game.hand[QUEEN_OF_SPADES]) & (CARD_SUITS == SPADES) & (CARD_RANKS <= 9)

    def_lead = -ranks * 2.0 - card_suit_len * 1.5 + jnp.where(spade_flush, 40.0 + ranks, 0.0)
    # Follow: duck with highest losing card; if forced win on clean last trick, dump highest
    forced_win = jnp.where(
        (game.trick_position == 3) & (~table_pts),
        200.0 + ranks,
        -ranks,
    )
    def_follow = jnp.where(can_lose, jnp.where(losing, 150.0 + ranks, -100.0), forced_win)
    # First trick has no points -> dump highest card
    def_follow = jnp.where(game.trick_index == 0, 250.0 + ranks, def_follow)
    # Void discard: Q♠ -> A♠/K♠ (if Q♠ unseen) -> high hearts -> highest off-suit card
    def_discard = ranks * 2.0
    def_discard += jnp.where(CARD_SUITS == HEARTS, 120.0 + ranks * 2.0, 0.0)
    def_discard += jnp.where((~queen_seen) & (CARD_SUITS == SPADES) & (CARD_RANKS >= 11), 220.0 + ranks, 0.0)
    def_discard += jnp.where(cards == QUEEN_OF_SPADES, 400.0, 0.0)

    def_scores = jnp.where(leading, def_lead, jnp.where(can_follow, def_follow, def_discard))

    # --- Moon-Shooting play scores (win tricks, keep high cards, lead winners) ---
    moon_lead = ranks * 3.0 + jnp.where(CARD_SUITS == HEARTS, 20.0, 0.0)
    moon_follow = jnp.where(winning, 200.0 + ranks, -ranks)
    moon_discard = -ranks * 2.0 - jnp.where(POINT_CARD_MASK, 300.0, 0.0)
    moon_scores = jnp.where(leading, moon_lead, jnp.where(can_follow, moon_follow, moon_discard))

    scores = jnp.where(moon_attempt, moon_scores, def_scores)
    scores += jax.random.uniform(key, (NUM_CARDS,), maxval=1e-3)
    masked = jnp.where(game.action_mask, scores, -jnp.inf)
    return jnp.argmax(masked).astype(jnp.int32)


# ---------------------------------------------------------------------------
# 2. Feature Engineering (State Representation)
# ---------------------------------------------------------------------------


class ExtractedFeatures(NamedTuple):
    """Structured features for the Slot-Equivariant Policy & Value Network."""

    global_feat: jax.Array  # [B, 378]
    play_slot_feat: jax.Array  # [B, 13, 18]
    pass_slot_feat: jax.Array  # [B, 13, 18]
    pass_combo_feat: jax.Array  # [B, 286, 4]


def _extract_single_features(obs: ClassicSingleAgentObservation) -> ExtractedFeatures:
    """Extract rich, seat-canonicalized features for a single observation."""
    game = obs.match.game
    me = game.player.astype(jnp.int32)
    rel_seats = (me + jnp.arange(NUM_PLAYERS, dtype=jnp.int32)) % NUM_PLAYERS

    # --- A. 6-Channel Card State Map (52 x 6 = 312 dims) ---
    my_hand = game.hand.astype(jnp.float32)

    curr_trick = game.current_trick
    curr_valid = curr_trick >= 0
    safe_curr = jnp.clip(curr_trick.astype(jnp.int32), 0, NUM_CARDS - 1)
    on_table = (
        jnp.zeros((NUM_CARDS,), dtype=jnp.float32)
        .at[safe_curr]
        .max(curr_valid.astype(jnp.float32))
    )

    hist = game.trick_history.reshape(-1)
    hist_valid = hist >= 0
    safe_hist = jnp.clip(hist.astype(jnp.int32), 0, NUM_CARDS - 1)
    played_history = (
        jnp.zeros((NUM_CARDS,), dtype=jnp.float32)
        .at[safe_hist]
        .max(hist_valid.astype(jnp.float32))
    )

    unseen = jnp.clip(1.0 - my_hand - on_table - played_history, 0.0, 1.0)

    passed_ids = obs.match.cards_passed
    passed_valid = passed_ids >= 0
    safe_passed = jnp.clip(passed_ids.astype(jnp.int32), 0, NUM_CARDS - 1)
    passed_mask = (
        jnp.zeros((NUM_CARDS,), dtype=jnp.float32)
        .at[safe_passed]
        .max(passed_valid.astype(jnp.float32))
    )

    rcvd_ids = obs.match.cards_received
    rcvd_valid = rcvd_ids >= 0
    safe_rcvd = jnp.clip(rcvd_ids.astype(jnp.int32), 0, NUM_CARDS - 1)
    rcvd_mask = (
        jnp.zeros((NUM_CARDS,), dtype=jnp.float32)
        .at[safe_rcvd]
        .max(rcvd_valid.astype(jnp.float32))
    )

    still_out_passed = passed_mask * unseen

    # --- B. Void Status (4 players x 4 suits = 16 dims) ---
    first_trick_cards = game.trick_history[0]
    safe_first = jnp.clip(first_trick_cards.astype(jnp.int32), 0, NUM_CARDS - 1)
    t0_led_suit = CARD_SUITS[safe_first[0]]
    t0_same_suit = (first_trick_cards >= 0) & (CARD_SUITS[safe_first] == t0_led_suit)
    t0_ranks = jnp.where(t0_same_suit, CARD_RANKS[safe_first], -1)
    t0_winner_offset = jnp.argmax(t0_ranks).astype(jnp.int32)
    t0_leader = jnp.where(
        game.trick_index > 0,
        (game.trick_winners[0].astype(jnp.int32) - t0_winner_offset) % NUM_PLAYERS,
        game.leader.astype(jnp.int32),
    )
    prev_winners = jnp.clip(game.trick_winners[:-1].astype(jnp.int32), 0, NUM_PLAYERS - 1)
    trick_leaders = jnp.concatenate([t0_leader[None], prev_winners], axis=0)

    pos_offsets = jnp.arange(NUM_PLAYERS, dtype=jnp.int32)[None, :]
    hist_seats = (trick_leaders[:, None] + pos_offsets) % NUM_PLAYERS
    hist_cards = game.trick_history
    hist_played = hist_cards >= 0
    safe_hist_cards = jnp.clip(hist_cards.astype(jnp.int32), 0, NUM_CARDS - 1)
    hist_suits = CARD_SUITS[safe_hist_cards]
    hist_led_suits = hist_suits[:, 0:1]
    hist_showed_void = hist_played & (hist_suits != hist_led_suits)

    curr_seats = (game.leader.astype(jnp.int32) + jnp.arange(NUM_PLAYERS, dtype=jnp.int32)) % NUM_PLAYERS
    curr_suits = CARD_SUITS[safe_curr]
    curr_led_suit = curr_suits[0]
    curr_showed_void = curr_valid & (curr_suits != curr_led_suit)

    void_matrix = jnp.zeros((NUM_PLAYERS, NUM_SUITS), dtype=jnp.float32)
    void_matrix = void_matrix.at[
        hist_seats.reshape(-1),
        jnp.broadcast_to(hist_led_suits, (13, 4)).reshape(-1),
    ].max(hist_showed_void.reshape(-1).astype(jnp.float32))
    void_matrix = void_matrix.at[
        curr_seats,
        jnp.full((NUM_PLAYERS,), curr_led_suit, dtype=jnp.int32),
    ].max(curr_showed_void.astype(jnp.float32))

    my_suit_counts = jnp.array(
        [jnp.sum(my_hand * (CARD_SUITS == s)) for s in range(NUM_SUITS)],
        dtype=jnp.float32,
    )
    void_matrix = void_matrix.at[me].set((my_suit_counts == 0).astype(jnp.float32))
    rel_voids = void_matrix[rel_seats].reshape(-1)

    # --- C. Progress & Current Trick Context ---
    trick_idx_norm = game.trick_index.astype(jnp.float32) / 12.0
    pos_onehot = jax.nn.one_hot(game.trick_position, NUM_PLAYERS)
    hearts_broken = game.hearts_broken.astype(jnp.float32)
    is_pass_phase = (obs.match.phase == PASS).astype(jnp.float32)

    has_led_card = curr_valid[0]
    led_suit_onehot = jnp.where(
        has_led_card,
        jax.nn.one_hot(curr_led_suit, NUM_SUITS),
        jnp.zeros((NUM_SUITS,), dtype=jnp.float32),
    )
    curr_same_suit = curr_valid & (curr_suits == curr_led_suit)
    curr_high_rank = jnp.max(
        jnp.where(curr_same_suit, CARD_RANKS[safe_curr].astype(jnp.float32), -1.0)
    )
    curr_high_rank_norm = jnp.where(has_led_card, (curr_high_rank + 1.0) / 13.0, 0.0)
    curr_trick_points = (
        jnp.sum(
            jnp.where(
                curr_valid,
                HEART_MASK[safe_curr].astype(jnp.float32)
                + 13.0 * (safe_curr == QUEEN_OF_SPADES).astype(jnp.float32),
                0.0,
            )
        )
        / 26.0
    )
    rel_leader = jax.nn.one_hot(
        (game.leader.astype(jnp.int32) - me) % NUM_PLAYERS, NUM_PLAYERS
    )

    # --- D. Scores, Q♠ Status & Moon-Shot Threat ---
    rel_penalties = game.penalties[rel_seats].astype(jnp.float32) / 26.0
    rel_match_scores = obs.match.match_scores[rel_seats].astype(jnp.float32) / 100.0
    rel_hand_sizes = game.hand_sizes[rel_seats].astype(jnp.float32) / 13.0

    qs_status = jnp.array(
        [
            my_hand[QUEEN_OF_SPADES],
            on_table[QUEEN_OF_SPADES],
            played_history[QUEEN_OF_SPADES],
            unseen[QUEEN_OF_SPADES],
        ],
        dtype=jnp.float32,
    )

    penalties_f = game.penalties[rel_seats].astype(jnp.float32)
    total_penalties = jnp.sum(penalties_f)
    can_still_shoot = (total_penalties == 0.0) | (penalties_f == total_penalties)
    moon_threat_rel = can_still_shoot.astype(jnp.float32) * (total_penalties / 26.0)
    someone_stopped_moon = (
        jnp.sum((penalties_f > 0).astype(jnp.int32)) >= 2
    ).astype(jnp.float32)

    pass_dir_onehot = jax.nn.one_hot(obs.match.pass_direction, 4)
    unseen_suit_counts = jnp.array(
        [jnp.sum(unseen * (CARD_SUITS == s)) / 13.0 for s in range(NUM_SUITS)],
        dtype=jnp.float32,
    )

    global_feat = jnp.concatenate(
        [
            my_hand,
            on_table,
            played_history,
            unseen,
            still_out_passed,
            rcvd_mask,
            rel_voids,
            jnp.array(
                [
                    trick_idx_norm,
                    hearts_broken,
                    is_pass_phase,
                    curr_high_rank_norm,
                    curr_trick_points,
                    someone_stopped_moon,
                ],
                dtype=jnp.float32,
            ),
            pos_onehot,
            led_suit_onehot,
            rel_leader,
            rel_penalties,
            rel_match_scores,
            rel_hand_sizes,
            qs_status,
            moon_threat_rel,
            pass_dir_onehot,
            my_suit_counts / 13.0,
            unseen_suit_counts,
        ],
        axis=0,
    )  # 378 dims

    # --- E. Per-Slot Equivariant Features (13 x 18) ---
    def _build_slot_features(slot_cards: jax.Array, mask_13: jax.Array) -> jax.Array:
        valid_slot = (slot_cards >= 0).astype(jnp.float32)
        safe_c = jnp.clip(slot_cards.astype(jnp.int32), 0, NUM_CARDS - 1)
        suits = CARD_SUITS[safe_c]
        ranks = CARD_RANKS[safe_c].astype(jnp.float32)

        suit_oh = jax.nn.one_hot(suits, NUM_SUITS)
        rank_norm = (ranks / 12.0)[:, None]
        is_qs = (safe_c == QUEEN_OF_SPADES).astype(jnp.float32)[:, None]
        is_2c = (safe_c == TWO_OF_CLUBS).astype(jnp.float32)[:, None]
        is_heart = (suits == HEARTS).astype(jnp.float32)[:, None]
        is_point = POINT_CARD_MASK[safe_c].astype(jnp.float32)[:, None]
        is_high_spade = ((suits == SPADES) & (ranks >= 10)).astype(jnp.float32)[:, None]

        matches_led = (has_led_card & (suits == curr_led_suit)).astype(jnp.float32)[:, None]
        beats_curr = (
            has_led_card & (suits == curr_led_suit) & (ranks > curr_high_rank)
        ).astype(jnp.float32)[:, None]
        ducks_curr = (
            has_led_card & (suits == curr_led_suit) & (ranks < curr_high_rank)
        ).astype(jnp.float32)[:, None]

        same_suit_mat = CARD_SUITS[None, :] == suits[:, None]
        lower_mat = same_suit_mat & (CARD_RANKS[None, :] < ranks[:, None])
        higher_mat = same_suit_mat & (CARD_RANKS[None, :] > ranks[:, None])
        unseen_lower = (jnp.sum(lower_mat * unseen[None, :], axis=1) / 13.0)[:, None]
        unseen_higher = (jnp.sum(higher_mat * unseen[None, :], axis=1) / 13.0)[:, None]
        my_same_suit_cnt = (jnp.sum(same_suit_mat * my_hand[None, :], axis=1) / 13.0)[:, None]

        return jnp.concatenate(
            [
                suit_oh,
                rank_norm,
                is_qs,
                is_2c,
                is_heart,
                is_point,
                is_high_spade,
                matches_led,
                beats_curr,
                ducks_curr,
                unseen_lower,
                unseen_higher,
                my_same_suit_cnt,
                valid_slot[:, None],
                mask_13.astype(jnp.float32)[:, None],
            ],
            axis=-1,
        )

    play_slot_feat = _build_slot_features(obs.play_hand_cards, obs.play_action_mask)
    pass_slot_feat = _build_slot_features(
        obs.pass_hand_cards, jnp.ones((HAND_SIZE,), dtype=jnp.bool_)
    )

    # --- F. Pass Combination Structural Features (286 x 4) ---
    combos = PASS_COMBINATIONS.astype(jnp.int32)
    pass_c = jnp.clip(obs.pass_hand_cards.astype(jnp.int32), 0, NUM_CARDS - 1)
    pass_suits = CARD_SUITS[pass_c]
    pass_ranks = CARD_RANKS[pass_c].astype(jnp.float32)
    combo_suits = pass_suits[combos]
    combo_ranks = pass_ranks[combos]

    suit_counts = jnp.bincount(pass_suits, length=NUM_SUITS)
    selected_suit_counts = jnp.stack(
        [jnp.sum(combo_suits == s, axis=1) for s in range(NUM_SUITS)], axis=1
    )
    creates_void = (suit_counts[None, :] > 0) & (selected_suit_counts == suit_counts[None, :])
    creates_minor_void = (
        creates_void[:, DIAMONDS]
        | (creates_void[:, CLUBS] & (~my_hand[TWO_OF_CLUBS].astype(jnp.bool_)))
    ).astype(jnp.float32)[:, None]
    any_void = jnp.any(creates_void, axis=1).astype(jnp.float32)[:, None]
    low_spades_passed = (
        jnp.sum((combo_suits == SPADES) & (combo_ranks <= 9.0), axis=1).astype(jnp.float32)[:, None]
        / 3.0
    )
    rank_sum_norm = (jnp.sum(combo_ranks, axis=1) / 36.0)[:, None]

    pass_combo_feat = jnp.concatenate(
        [creates_minor_void, any_void, low_spades_passed, rank_sum_norm], axis=-1
    )

    return ExtractedFeatures(
        global_feat=global_feat,
        play_slot_feat=play_slot_feat,
        pass_slot_feat=pass_slot_feat,
        pass_combo_feat=pass_combo_feat,
    )


extract_features_batch = jax.vmap(_extract_single_features)


# ---------------------------------------------------------------------------
# 3. Slot-Equivariant Actor-Critic Network (Pure JAX)
# ---------------------------------------------------------------------------


def init_params(key: jax.Array, hidden_dim: int = 192, slot_dim: int = 64) -> dict:
    keys = jax.random.split(key, 14)

    def linear(k, in_d, out_d, scale=1.0):
        w = jax.random.normal(k, (in_d, out_d), dtype=jnp.float32) * (
            scale / jnp.sqrt(float(in_d))
        )
        b = jnp.zeros((out_d,), dtype=jnp.float32)
        return {"w": w, "b": b}

    d_global = 378
    d_slot = 18
    d_combo = 4

    return {
        "g_fc1": linear(keys[0], d_global, hidden_dim, scale=jnp.sqrt(2.0)),
        "g_fc2": linear(keys[1], hidden_dim, hidden_dim, scale=jnp.sqrt(2.0)),
        "v_fc1": linear(keys[2], hidden_dim, slot_dim, scale=jnp.sqrt(2.0)),
        "v_out": linear(keys[3], slot_dim, 1, scale=0.1),
        "play_ctx": linear(keys[4], hidden_dim, slot_dim, scale=jnp.sqrt(2.0)),
        "play_slot1": linear(keys[5], d_slot, slot_dim, scale=jnp.sqrt(2.0)),
        "play_slot2": linear(keys[6], slot_dim * 2, slot_dim, scale=jnp.sqrt(2.0)),
        "play_out": linear(keys[7], slot_dim, 1, scale=0.01),
        "pass_ctx": linear(keys[8], hidden_dim, slot_dim, scale=jnp.sqrt(2.0)),
        "pass_slot1": linear(keys[9], d_slot, slot_dim, scale=jnp.sqrt(2.0)),
        "pass_slot2": linear(keys[10], slot_dim, 16, scale=jnp.sqrt(2.0)),
        "pass_slot_score": linear(keys[11], 16, 1, scale=0.05),
        "pass_combo_w": linear(keys[12], 16 + d_combo, 1, scale=0.05),
    }


def _apply_linear(x: jax.Array, layer: dict) -> jax.Array:
    return x @ layer["w"] + layer["b"]


def forward_actor_critic(
    params: dict, obs: ClassicSingleAgentObservation
) -> tuple[jax.Array, jax.Array, jax.Array]:
    feats = extract_features_batch(obs)
    return _forward_from_features(params, feats)


def _forward_single(
    params: dict, obs: ClassicSingleAgentObservation
) -> tuple[jax.Array, jax.Array, jax.Array]:
    feats = _extract_single_features(obs)
    batched_feats = jax.tree.map(lambda x: x[None, ...], feats)
    pass_l, play_l, val = _forward_from_features(params, batched_feats)
    return pass_l[0], play_l[0], val[0]


def _forward_from_features(
    params: dict, feats: ExtractedFeatures
) -> tuple[jax.Array, jax.Array, jax.Array]:
    g = jax.nn.silu(_apply_linear(feats.global_feat, params["g_fc1"]))
    g = jax.nn.silu(_apply_linear(g, params["g_fc2"]))

    v_h = jax.nn.silu(_apply_linear(g, params["v_fc1"]))
    value = _apply_linear(v_h, params["v_out"]).squeeze(-1)

    play_ctx = _apply_linear(g, params["play_ctx"])[:, None, :]
    play_s = jax.nn.silu(
        _apply_linear(feats.play_slot_feat, params["play_slot1"]) + play_ctx
    )
    hand_summary = jnp.mean(play_s, axis=1, keepdims=True)
    play_cat = jnp.concatenate(
        [play_s, jnp.broadcast_to(hand_summary, play_s.shape)], axis=-1
    )
    play_h = jax.nn.silu(_apply_linear(play_cat, params["play_slot2"]))
    play_logits = _apply_linear(play_h, params["play_out"]).squeeze(-1)

    pass_ctx = _apply_linear(g, params["pass_ctx"])[:, None, :]
    pass_s = jax.nn.silu(
        _apply_linear(feats.pass_slot_feat, params["pass_slot1"]) + pass_ctx
    )
    pass_emb = jax.nn.silu(_apply_linear(pass_s, params["pass_slot2"]))
    slot_danger = _apply_linear(pass_emb, params["pass_slot_score"]).squeeze(-1)

    combos = PASS_COMBINATIONS.astype(jnp.int32)
    base_triple_score = jnp.sum(slot_danger[:, combos], axis=-1)
    triple_emb_sum = jnp.sum(pass_emb[:, combos, :], axis=2)
    combo_in = jnp.concatenate(
        [jax.nn.tanh(triple_emb_sum), feats.pass_combo_feat], axis=-1
    )
    combo_bonus = _apply_linear(combo_in, params["pass_combo_w"]).squeeze(-1)
    pass_logits = base_triple_score + combo_bonus

    return pass_logits, play_logits, value


def make_exportable_policy(params: dict):
    """Wrap trained parameters into the exact HEART leaderboard contract function."""

    def policy(observation: ClassicSingleAgentObservation):
        pass_logits, play_logits, _ = forward_actor_critic(params, observation)
        return pass_logits.astype(jnp.float32), play_logits.astype(jnp.float32)

    return policy


# ---------------------------------------------------------------------------
# 4. Pure JAX Adam Optimizer
# ---------------------------------------------------------------------------


class AdamState(NamedTuple):
    step: jax.Array
    m: dict
    v: dict


def adam_init(params: dict) -> AdamState:
    return AdamState(
        step=jnp.asarray(0, dtype=jnp.int32),
        m=jax.tree.map(jnp.zeros_like, params),
        v=jax.tree.map(jnp.zeros_like, params),
    )


def adam_update(
    params: dict,
    grads: dict,
    opt_state: AdamState,
    lr: float | jax.Array = 3e-4,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    max_grad_norm: float = 0.5,
) -> tuple[dict, AdamState]:
    sq_norm = sum(jnp.sum(jnp.square(g)) for g in jax.tree.leaves(grads))
    grad_norm = jnp.sqrt(sq_norm + 1e-12)
    clip_scale = jnp.minimum(1.0, max_grad_norm / grad_norm)
    grads = jax.tree.map(lambda g: g * clip_scale, grads)

    step = opt_state.step + 1
    m = jax.tree.map(lambda m_i, g_i: b1 * m_i + (1.0 - b1) * g_i, opt_state.m, grads)
    v = jax.tree.map(
        lambda v_i, g_i: b2 * v_i + (1.0 - b2) * jnp.square(g_i), opt_state.v, grads
    )
    m_hat = jax.tree.map(lambda m_i: m_i / (1.0 - b1**step), m)
    v_hat = jax.tree.map(lambda v_i: v_i / (1.0 - b2**step), v)
    new_params = jax.tree.map(
        lambda p_i, mh_i, vh_i: p_i - lr * mh_i / (jnp.sqrt(vh_i) + eps),
        params,
        m_hat,
        v_hat,
    )
    return new_params, AdamState(step=step, m=m, v=v)


# ---------------------------------------------------------------------------
# 5. Unified Multi-Opponent & Self-Play Environment Wrapper (Pure JAX)
# ---------------------------------------------------------------------------


class PoolEnvState(NamedTuple):
    """State for one match tracking all 4 seats' hand-slot layouts for Self-Play."""

    match: ClassicState
    pass_hands: jax.Array  # (4, 13) int8
    play_hands: jax.Array  # (4, 13) int8
    opp_key: jax.Array
    learner_seat: jax.Array  # scalar int32 in 0..3


def _all_seat_slots(state: ClassicState) -> jax.Array:
    return jax.vmap(
        lambda held: jnp.nonzero(held, size=HAND_SIZE, fill_value=-1)[0].astype(jnp.int8)
    )(state.game.hands)


def _seat_obs(
    match: ClassicState, seat: jax.Array, pass_hands: jax.Array, play_hands: jax.Array
) -> ClassicSingleAgentObservation:
    c_obs = observe_classic(match, seat)
    p_hand = pass_hands[seat]
    pl_hand = play_hands[seat]
    safe = jnp.clip(pl_hand.astype(jnp.int32), 0, NUM_CARDS - 1)
    play_mask = (pl_hand >= 0) & c_obs.play_action_mask[safe]
    return ClassicSingleAgentObservation(
        match=c_obs,
        pass_hand_cards=p_hand,
        play_hand_cards=pl_hand,
        pass_action_mask=c_obs.pass_action_mask,
        play_action_mask=play_mask,
    )


def _sync_all_hands(
    before: ClassicState,
    after: ClassicState,
    pass_hands: jax.Array,
    play_hands: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    fresh = _all_seat_slots(after)
    new_deal = after.deal_index != before.deal_index
    after_pass = (before.phase == PASS) & (after.phase == PLAY) & (~new_deal)
    return (
        jnp.where(new_deal, fresh, pass_hands),
        jnp.where(new_deal | after_pass, fresh, play_hands),
    )


def make_pool_env_ops(opp_kind: str):
    """Create JIT/vmap-compatible reset & step functions for a specific opponent kind.

    opp_kind: 'rule-hard' | 'rule-medium' | 'custom-heuristic' | 'self-play'
    """
    core = ClassicEnv()
    hard_pass = make_rule_pass_policy("hard")
    hard_play = make_rule_policy("hard")
    med_pass = make_rule_pass_policy("medium")
    med_play = make_rule_policy("medium")

    def _choose_opp_action(
        match: ClassicState,
        pass_hands: jax.Array,
        play_hands: jax.Array,
        key: jax.Array,
        opp_params: dict,
    ) -> jax.Array:
        seat = match.active_player.astype(jnp.int32)
        c_obs = observe_classic(match, seat)

        if opp_kind == "rule-hard":
            return jax.lax.cond(
                match.phase == PASS,
                lambda _: hard_pass(c_obs, key),
                lambda _: hard_play(c_obs.game, key),
                operand=None,
            )
        if opp_kind == "rule-medium":
            return jax.lax.cond(
                match.phase == PASS,
                lambda _: med_pass(c_obs, key),
                lambda _: med_play(c_obs.game, key),
                operand=None,
            )
        if opp_kind == "custom-heuristic":
            return jax.lax.cond(
                match.phase == PASS,
                lambda _: custom_heuristic_pass(c_obs, key),
                lambda _: custom_heuristic_play(c_obs, key),
                operand=None,
            )
        # opp_kind == "self-play": run frozen snapshot `opp_params`
        s_obs = _seat_obs(match, seat, pass_hands, play_hands)
        pass_l, play_l, _ = _forward_single(opp_params, s_obs)
        # Sample with slight low temperature (0.5) for diverse yet strong self-play
        pass_masked = jnp.where(s_obs.pass_action_mask, pass_l * 2.0, -1e9)
        play_masked = jnp.where(s_obs.play_action_mask, play_l * 2.0, -1e9)
        p_act = jax.random.categorical(key, pass_masked).astype(jnp.int32)
        slot_act = jax.random.categorical(key, play_masked).astype(jnp.int32)
        card_act = s_obs.play_hand_cards[slot_act].astype(jnp.int32)
        return jnp.where(match.phase == PASS, p_act, card_act)

    def _advance(
        match: ClassicState,
        pass_hands: jax.Array,
        play_hands: jax.Array,
        learner_seat: jax.Array,
        opp_key: jax.Array,
        opp_params: dict,
        total_reward: jax.Array,
        deal_completed: jax.Array,
    ):
        def cond(carry):
            m = carry[0]
            return (~m.terminated) & (m.active_player != learner_seat)

        def body(carry):
            m, ph, plh, k, rew, dc = carry
            k, act_k = jax.random.split(k)
            act = _choose_opp_action(m, ph, plh, act_k, opp_params)
            nm, _, step_r, _, info = core.step(m, act)
            nph, nplh = _sync_all_hands(m, nm, ph, plh)
            return (
                nm,
                nph,
                nplh,
                k,
                rew + step_r[learner_seat],
                dc | info.deal_completed,
            )

        return jax.lax.while_loop(
            cond,
            body,
            (match, pass_hands, play_hands, opp_key, total_reward, deal_completed),
        )

    def reset(
        key: jax.Array, learner_seat: jax.Array, opp_params: dict
    ) -> tuple[PoolEnvState, ClassicSingleAgentObservation]:
        m_key, o_key = jax.random.split(key)
        match, _ = core.reset(m_key)
        hands = _all_seat_slots(match)
        match, ph, plh, o_key, _, _ = _advance(
            match,
            hands,
            hands,
            learner_seat,
            o_key,
            opp_params,
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(False),
        )
        state = PoolEnvState(match, ph, plh, o_key, learner_seat)
        return state, _seat_obs(match, learner_seat, ph, plh)

    def step(
        state: PoolEnvState,
        action: jax.Array,
        opp_params: dict,
        reset_key: jax.Array,
    ):
        seat = state.learner_seat
        pl_hand = state.play_hands[seat]
        safe_slot = jnp.clip(action, 0, HAND_SIZE - 1)
        core_action = jnp.where(
            state.match.phase == PASS,
            action,
            pl_hand[safe_slot].astype(jnp.int32),
        )
        nm, _, step_r, _, info = core.step(state.match, core_action)
        nph, nplh = _sync_all_hands(state.match, nm, state.pass_hands, state.play_hands)
        nm, nph, nplh, nkey, total_r, deal_done = _advance(
            nm,
            nph,
            nplh,
            seat,
            state.opp_key,
            opp_params,
            step_r[seat],
            info.deal_completed,
        )
        terminated = nm.terminated
        next_state = PoolEnvState(nm, nph, nplh, nkey, seat)
        next_obs = _seat_obs(nm, seat, nph, nplh)

        # Auto-reset if 100-point match ended
        fresh_state, fresh_obs = reset(reset_key, seat, opp_params)
        final_state = jax.tree.map(
            lambda f, n: jnp.where(terminated, f, n), fresh_state, next_state
        )
        final_obs = jax.tree.map(
            lambda f, n: jnp.where(terminated, f, n), fresh_obs, next_obs
        )
        return final_state, final_obs, total_r, deal_done | terminated, deal_done

    return reset, step


# ---------------------------------------------------------------------------
# 6. Stage 1: Behavioral Cloning (BC) Warm-Start
# ---------------------------------------------------------------------------


def make_bc_step(
    bc_envs: tuple,
    bc_rollout_steps: int = 28,
    bc_lr: float = 1e-3,
):
    """Build a JIT-compiled Behavioral Cloning step using rule-hard & custom-heuristic teachers."""
    hard_pass = make_rule_pass_policy("hard")
    hard_play = make_rule_policy("hard")

    def _teacher_action_single(obs: ClassicSingleAgentObservation, key: jax.Array, use_custom: bool):
        if use_custom:
            p_act = custom_heuristic_pass(obs.match, key)
            c_act = custom_heuristic_play(obs.match, key)
        else:
            p_act = hard_pass(obs.match, key)
            c_act = hard_play(obs.match.game, key)
        slot_act = jnp.argmax(obs.play_hand_cards == c_act).astype(jnp.int32)
        return jnp.where(obs.match.phase == PASS, p_act, slot_act)

    @jax.jit
    def bc_iteration(params, opt_state, group_states, group_obs, rng_key):
        # Collect teacher trajectories from all groups
        def collect_body(carry, _):
            g_states, g_obs, key = carry
            key, t_key, r_key = jax.random.split(key, 3)

            obs_list, act_list, pass_list = [], [], []
            next_states, next_obs = [], []
            for idx, ((_, step_fn), st, ob) in enumerate(zip(bc_envs, g_states, g_obs)):
                n_env = ob.play_hand_cards.shape[0]
                t_keys = jax.random.split(jax.random.fold_in(t_key, idx), n_env)
                r_keys = jax.random.split(jax.random.fold_in(r_key, idx), n_env)
                use_custom = (idx % 2) == 1
                teacher_acts = jax.vmap(
                    lambda o, k: _teacher_action_single(o, k, use_custom)
                )(ob, t_keys)
                ns, no, _, _, _ = jax.vmap(
                    lambda s, a, rk: step_fn(s, a, params, rk)
                )(st, teacher_acts, r_keys)
                next_states.append(ns)
                next_obs.append(no)
                obs_list.append(ob)
                act_list.append(teacher_acts)
                pass_list.append(ob.match.phase == PASS)

            merged_obs = jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *obs_list)
            merged_act = jnp.concatenate(act_list, axis=0)
            merged_pass = jnp.concatenate(pass_list, axis=0)
            return (tuple(next_states), tuple(next_obs), key), (
                merged_obs,
                merged_act,
                merged_pass,
            )

        (group_states, group_obs, rng_key), (all_obs, all_act, all_pass) = jax.lax.scan(
            collect_body,
            (group_states, group_obs, rng_key),
            None,
            length=bc_rollout_steps,
        )

        # Flatten [T, B, ...] -> [T*B, ...]
        total_samples = all_act.size
        flat_obs = jax.tree.map(
            lambda x: x.reshape((total_samples, *x.shape[2:])), all_obs
        )
        flat_act = all_act.reshape((total_samples,))
        flat_pass = all_pass.reshape((total_samples,))

        # 2 epochs of 8 minibatches of masked Cross-Entropy
        num_mb = 8
        mb_size = total_samples // num_mb

        def bc_epoch(carry, _):
            p, opt, key = carry
            key, perm_k = jax.random.split(key)
            mb_idxs = jax.random.permutation(perm_k, total_samples).reshape(
                (num_mb, mb_size)
            )

            def mb_step(inner, idxs):
                w, o_st = inner
                mb_o = jax.tree.map(lambda x: x[idxs], flat_obs)
                mb_a = flat_act[idxs]
                mb_p = flat_pass[idxs]

                def ce_loss(weights):
                    pass_l, play_l, _ = forward_actor_critic(weights, mb_o)
                    pass_lp = jax.nn.log_softmax(
                        jnp.where(mb_o.pass_action_mask, pass_l, -1e9), axis=-1
                    )
                    play_lp = jax.nn.log_softmax(
                        jnp.where(mb_o.play_action_mask, play_l, -1e9), axis=-1
                    )
                    safe_play_a = jnp.clip(mb_a, 0, HAND_SIZE - 1)
                    nll_pass = -jnp.take_along_axis(pass_lp, mb_a[:, None], axis=-1).squeeze(-1)
                    nll_play = -jnp.take_along_axis(play_lp, safe_play_a[:, None], axis=-1).squeeze(-1)
                    loss = jnp.mean(jnp.where(mb_p, nll_pass, nll_play))

                    pred_pass = jnp.argmax(
                        jnp.where(mb_o.pass_action_mask, pass_l, -1e9), axis=-1
                    )
                    pred_play = jnp.argmax(
                        jnp.where(mb_o.play_action_mask, play_l, -1e9), axis=-1
                    )
                    acc = jnp.mean(jnp.where(mb_p, pred_pass == mb_a, pred_play == safe_play_a))
                    return loss, acc

                (loss, acc), grads = jax.value_and_grad(ce_loss, has_aux=True)(w)
                w, o_st = adam_update(w, grads, o_st, lr=bc_lr)
                return (w, o_st), (loss, acc)

            (p, opt), (losses, accs) = jax.lax.scan(mb_step, (p, opt), mb_idxs)
            return (p, opt, key), (jnp.mean(losses), jnp.mean(accs))

        (params, opt_state, rng_key), (losses, accs) = jax.lax.scan(
            bc_epoch, (params, opt_state, rng_key), None, length=2
        )
        return (
            params,
            opt_state,
            group_states,
            group_obs,
            rng_key,
            jnp.mean(losses),
            jnp.mean(accs),
        )

    return bc_iteration


# ---------------------------------------------------------------------------
# 7. Stage 2: Mixed-Opponent + Self-Play PPO Update
# ---------------------------------------------------------------------------


class Transition(NamedTuple):
    obs: ClassicSingleAgentObservation
    action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    reward: jax.Array
    done: jax.Array
    is_pass: jax.Array


def make_ppo_step(
    env_groups: tuple,
    group_sizes: tuple[int, ...],
    rollout_steps: int,
    total_iterations: int = 600,
    ppo_epochs: int = 4,
    num_minibatches: int = 8,
    gamma: float = 1.0,
    gae_lambda: float = 0.98,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef_play: float = 0.01,
    ent_coef_pass: float = 0.005,
    lr: float = 6e-4,
):
    """Build a JIT-compiled multi-group (rule-hard + custom-heuristic + self-play) PPO step."""
    total_envs = sum(group_sizes)
    batch_size = total_envs * rollout_steps
    minibatch_size = batch_size // num_minibatches

    offsets = []
    cur = 0
    for sz in group_sizes:
        offsets.append((cur, cur + sz))
        cur += sz

    def _masked_log_softmax_and_entropy(logits: jax.Array, mask: jax.Array):
        masked_logits = jnp.where(mask, logits, -1e9)
        log_probs = jax.nn.log_softmax(masked_logits, axis=-1)
        probs = jnp.where(mask, jnp.exp(log_probs), 0.0)
        entropy = -jnp.sum(probs * jnp.where(mask, log_probs, 0.0), axis=-1)
        return masked_logits, log_probs, entropy

    @jax.jit
    def train_iteration(params, opt_state, opp_params, group_states, group_obs, rng_key):
        def rollout_body(carry, _):
            g_states, g_obs, key = carry
            key, act_key, reset_key = jax.random.split(key, 3)

            flat_obs = jax.tree.map(
                lambda *xs: jnp.concatenate(xs, axis=0), *g_obs
            )
            pass_logits, play_logits, values = forward_actor_critic(params, flat_obs)

            is_pass = flat_obs.match.phase == PASS
            masked_pass, pass_logp, _ = _masked_log_softmax_and_entropy(
                pass_logits, flat_obs.pass_action_mask
            )
            masked_play, play_logp, _ = _masked_log_softmax_and_entropy(
                play_logits, flat_obs.play_action_mask
            )

            pass_act = jax.random.categorical(act_key, masked_pass, axis=-1)
            play_act = jax.random.categorical(act_key, masked_play, axis=-1)
            actions = jnp.where(is_pass, pass_act, play_act).astype(jnp.int32)

            chosen_pass_logp = jnp.take_along_axis(
                pass_logp, pass_act[:, None], axis=-1
            ).squeeze(-1)
            chosen_play_logp = jnp.take_along_axis(
                play_logp, play_act[:, None], axis=-1
            ).squeeze(-1)
            log_probs = jnp.where(is_pass, chosen_pass_logp, chosen_play_logp)

            next_s_list, next_o_list, rew_list, done_list, deal_list = [], [], [], [], []
            for g_idx, ((_, step_fn), st, (lo, hi)) in enumerate(
                zip(env_groups, g_states, offsets)
            ):
                g_acts = actions[lo:hi]
                r_keys = jax.random.split(jax.random.fold_in(reset_key, g_idx), hi - lo)
                ns, no, rw, dn, dl = jax.vmap(
                    lambda s, a, rk: step_fn(s, a, opp_params, rk)
                )(st, g_acts, r_keys)
                next_s_list.append(ns)
                next_o_list.append(no)
                rew_list.append(rw)
                done_list.append(dn)
                deal_list.append(dl)

            rewards_raw = jnp.concatenate(rew_list, axis=0)
            dones = jnp.concatenate(done_list, axis=0)
            deals_done = jnp.concatenate(deal_list, axis=0)

            transition = Transition(
                obs=flat_obs,
                action=actions,
                log_prob=log_probs,
                value=values,
                reward=rewards_raw / 26.0,
                done=dones,
                is_pass=is_pass,
            )
            return (tuple(next_s_list), tuple(next_o_list), key), (
                transition,
                rewards_raw,
                deals_done,
            )

        (group_states, group_obs, rng_key), (traj, raw_rewards, deals_done) = jax.lax.scan(
            rollout_body,
            (group_states, group_obs, rng_key),
            None,
            length=rollout_steps,
        )

        flat_last_obs = jax.tree.map(
            lambda *xs: jnp.concatenate(xs, axis=0), *group_obs
        )
        _, _, last_val = forward_actor_critic(params, flat_last_obs)

        def gae_body(carry, step_data):
            gae, next_val = carry
            tr: Transition = step_data
            not_done = 1.0 - tr.done.astype(jnp.float32)
            delta = tr.reward + gamma * next_val * not_done - tr.value
            gae = delta + gamma * gae_lambda * not_done * gae
            return (gae, tr.value), (gae, gae + tr.value)

        _, (advantages, returns) = jax.lax.scan(
            gae_body,
            (jnp.zeros_like(last_val), last_val),
            traj,
            reverse=True,
        )

        flat_traj = jax.tree.map(
            lambda x: x.reshape((batch_size, *x.shape[2:])), traj
        )
        flat_adv = advantages.reshape((batch_size,))
        flat_ret = returns.reshape((batch_size,))

        def ppo_epoch(carry, _):
            curr_params, curr_opt, key = carry
            key, perm_key = jax.random.split(key)
            mb_indices = jax.random.permutation(perm_key, batch_size).reshape(
                (num_minibatches, minibatch_size)
            )

            def minibatch_step(inner_carry, idxs):
                p, opt = inner_carry
                mb_tr = jax.tree.map(lambda x: x[idxs], flat_traj)
                mb_adv = flat_adv[idxs]
                mb_ret = flat_ret[idxs]
                mb_adv = (mb_adv - jnp.mean(mb_adv)) / (jnp.std(mb_adv) + 1e-8)

                def loss_fn(weights):
                    pass_logits, play_logits, v_pred = forward_actor_critic(
                        weights, mb_tr.obs
                    )
                    _, pass_logp, pass_ent = _masked_log_softmax_and_entropy(
                        pass_logits, mb_tr.obs.pass_action_mask
                    )
                    _, play_logp, play_ent = _masked_log_softmax_and_entropy(
                        play_logits, mb_tr.obs.play_action_mask
                    )
                    safe_play_act = jnp.clip(mb_tr.action, 0, HAND_SIZE - 1)
                    new_pass_logp = jnp.take_along_axis(
                        pass_logp, mb_tr.action[:, None], axis=-1
                    ).squeeze(-1)
                    new_play_logp = jnp.take_along_axis(
                        play_logp, safe_play_act[:, None], axis=-1
                    ).squeeze(-1)
                    new_logp = jnp.where(mb_tr.is_pass, new_pass_logp, new_play_logp)
                    entropy = jnp.where(
                        mb_tr.is_pass,
                        ent_coef_pass * pass_ent,
                        ent_coef_play * play_ent,
                    )

                    ratio = jnp.exp(new_logp - mb_tr.log_prob)
                    surr1 = ratio * mb_adv
                    surr2 = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
                    policy_loss = -jnp.mean(jnp.minimum(surr1, surr2))

                    v_clipped = mb_tr.value + jnp.clip(
                        v_pred - mb_tr.value, -clip_eps, clip_eps
                    )
                    vf_loss1 = jnp.square(v_pred - mb_ret)
                    vf_loss2 = jnp.square(v_clipped - mb_ret)
                    value_loss = 0.5 * jnp.mean(jnp.maximum(vf_loss1, vf_loss2))

                    total_loss = policy_loss + vf_coef * value_loss - jnp.mean(entropy)
                    return total_loss, (policy_loss, value_loss, jnp.mean(entropy))

                (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(p)
                total_steps = float(max(total_iterations, 1) * ppo_epochs * num_minibatches)
                progress = jnp.minimum(1.0, opt.step.astype(jnp.float32) / total_steps)
                curr_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + jnp.cos(jnp.pi * progress)))
                p, opt = adam_update(p, grads, opt, lr=curr_lr)
                return (p, opt), (loss, *aux)

            (curr_params, curr_opt), metrics = jax.lax.scan(
                minibatch_step, (curr_params, curr_opt), mb_indices
            )
            return (curr_params, curr_opt, key), metrics

        (params, opt_state, rng_key), epoch_metrics = jax.lax.scan(
            ppo_epoch, (params, opt_state, rng_key), None, length=ppo_epochs
        )

        # Report penalty/deal overall AND specifically vs rule-hard (group 0)
        lo0, hi0 = offsets[0]
        hard_penalty = -jnp.sum(raw_rewards[:, lo0:hi0]) / jnp.maximum(
            jnp.sum(deals_done[:, lo0:hi0]), 1
        )
        all_penalty = -jnp.sum(raw_rewards) / jnp.maximum(jnp.sum(deals_done), 1)
        losses = tuple(jnp.mean(m) for m in epoch_metrics)
        return (
            params,
            opt_state,
            group_states,
            group_obs,
            rng_key,
            all_penalty,
            hard_penalty,
            jnp.sum(deals_done),
            losses,
        )

    return train_iteration


# ---------------------------------------------------------------------------
# 8. League Evaluation Helpers
# ---------------------------------------------------------------------------


def make_rule_submission(difficulty: str) -> heart.Submission:
    """Wrap built-in rule pass & play policies into a batched league Submission."""
    pass_pol = make_rule_pass_policy(difficulty)
    play_pol = make_rule_policy(difficulty)

    def _single(obs: ClassicSingleAgentObservation):
        key = jax.random.key(0)
        p_act = pass_pol(obs.match, key)
        pass_logits = jax.nn.one_hot(p_act, NUM_PASS_ACTIONS, dtype=jnp.float32)
        c_act = play_pol(obs.match.game, key)
        play_logits = (obs.play_hand_cards == c_act).astype(jnp.float32)
        return pass_logits, play_logits

    return heart.Submission(
        name=f"rule-{difficulty}",
        call=jax.jit(jax.vmap(_single)),
        flops_per_decision=0.0,
        size_bytes=0,
    )


def make_custom_heuristic_submission() -> heart.Submission:
    """Wrap our custom Moon-Shooting + Void heuristic into a league Submission."""

    def _single(obs: ClassicSingleAgentObservation):
        key = jax.random.key(0)
        p_act = custom_heuristic_pass(obs.match, key)
        pass_logits = jax.nn.one_hot(p_act, NUM_PASS_ACTIONS, dtype=jnp.float32)
        c_act = custom_heuristic_play(obs.match, key)
        play_logits = (obs.play_hand_cards == c_act).astype(jnp.float32)
        return pass_logits, play_logits

    return heart.Submission(
        name="custom-heuristic",
        call=jax.jit(jax.vmap(_single)),
        flops_per_decision=0.0,
        size_bytes=0,
    )


# ---------------------------------------------------------------------------
# 9. Main CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a Slot-Equivariant BC + PPO + Self-Play agent for HEART."
    )
    parser.add_argument(
        "--bc-steps",
        type=int,
        default=40,
        help="Behavioral Cloning warm-start steps (0 to disable BC)",
    )
    parser.add_argument("--bc-lr", type=float, default=1e-3, help="BC learning rate")
    parser.add_argument("--iterations", type=int, default=600, help="PPO iterations")
    parser.add_argument(
        "--total-envs",
        type=int,
        default=256,
        help="Total parallel environments (must be divisible by 16)",
    )
    parser.add_argument("--rollout-steps", type=int, default=56, help="Steps per PPO rollout")
    parser.add_argument("--ppo-epochs", type=int, default=4, help="PPO epochs per iteration")
    parser.add_argument("--minibatches", type=int, default=8, help="Minibatches per epoch")
    parser.add_argument("--lr", type=float, default=6e-4, help="Initial PPO learning rate")
    parser.add_argument("--hidden-dim", type=int, default=192, help="Global trunk hidden size")
    parser.add_argument("--slot-dim", type=int, default=64, help="Slot equivariant hidden size")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed")
    parser.add_argument(
        "--opponent-pool",
        type=str,
        default="mixed",
        choices=("hard-only", "mixed"),
        help="'hard-only' trains vs rule-hard; 'mixed' uses 50% rule-hard, 25% custom-heuristic, 25% self-play",
    )
    parser.add_argument(
        "--selfplay-update-every",
        type=int,
        default=40,
        help="Refresh frozen Self-Play opponent snapshot every N PPO iterations",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="submissions/my-ppo-agent",
        help="Output submission directory",
    )
    parser.add_argument("--name", type=str, default="slot-ppo-sp", help="Submission alias")
    parser.add_argument(
        "--description",
        type=str,
        default="BC warm-start + Slot-equivariant PPO with custom heuristic & self-play pool",
        help="Submission description",
    )
    parser.add_argument(
        "--eval-league",
        action="store_true",
        help="Run official league evaluation after training & export",
    )
    args = parser.parse_args()

    print(f"[HEART BC+PPO+SP] Devices: {jax.devices()}")
    key = jax.random.key(args.seed)
    key, init_key, reset_key = jax.random.split(key, 3)

    params = init_params(init_key, hidden_dim=args.hidden_dim, slot_dim=args.slot_dim)
    param_count = sum(x.size for x in jax.tree.leaves(params))
    print(f"[HEART BC+PPO+SP] Parameters: {param_count:,} | Pool: {args.opponent_pool}")

    # Configure opponent pool groups
    if args.opponent_pool == "hard-only":
        group_kinds = ("rule-hard",)
        group_sizes = (args.total_envs,)
    else:
        n_hard = args.total_envs // 2
        n_custom = args.total_envs // 4
        n_sp = args.total_envs - n_hard - n_custom
        group_kinds = ("rule-hard", "custom-heuristic", "self-play")
        group_sizes = (n_hard, n_custom, n_sp)

    env_groups = tuple(make_pool_env_ops(kind) for kind in group_kinds)

    # Initialize parallel environments (balanced across all 4 seats 0, 1, 2, 3)
    opp_params = jax.tree.map(jnp.array, params)
    init_states, init_obs = [], []
    for g_idx, ((reset_fn, _), sz) in enumerate(zip(env_groups, group_sizes)):
        r_keys = jax.random.split(jax.random.fold_in(reset_key, g_idx), sz)
        seats = jnp.arange(sz, dtype=jnp.int32) % NUM_PLAYERS
        st, ob = jax.vmap(lambda rk, s: reset_fn(rk, s, opp_params))(r_keys, seats)
        init_states.append(st)
        init_obs.append(ob)
    group_states = tuple(init_states)
    group_obs = tuple(init_obs)

    # ------------------------------------------------------------------
    # Stage 1: Behavioral Cloning (BC) Warm-Start
    # ------------------------------------------------------------------
    start_time = time.perf_counter()
    if args.bc_steps > 0:
        print(
            f"\n[Stage 1: Behavioral Cloning] Running {args.bc_steps} BC steps "
            f"(Teachers: rule-hard + custom-heuristic)..."
        )
        bc_opt = adam_init(params)
        bc_step = make_bc_step(env_groups, bc_rollout_steps=28, bc_lr=args.bc_lr)
        for step_idx in range(1, args.bc_steps + 1):
            (
                params,
                bc_opt,
                group_states,
                group_obs,
                key,
                bc_loss,
                bc_acc,
            ) = bc_step(params, bc_opt, group_states, group_obs, key)
            if step_idx == 1 or step_idx % 10 == 0 or step_idx == args.bc_steps:
                elapsed = time.perf_counter() - start_time
                print(
                    f"  BC {step_idx:3d}/{args.bc_steps} | "
                    f"CE Loss: {float(bc_loss):.4f} | "
                    f"Teacher Match Acc: {float(bc_acc)*100:5.1f}% | "
                    f"Time: {elapsed:5.1f}s"
                )
        # Seed the initial self-play opponent snapshot with the BC-trained policy
        opp_params = jax.tree.map(jnp.array, params)

    # ------------------------------------------------------------------
    # Stage 2: Mixed-Opponent + Self-Play PPO
    # ------------------------------------------------------------------
    print(
        f"\n[Stage 2: PPO + Self-Play] Running {args.iterations} iterations "
        f"(groups: {dict(zip(group_kinds, group_sizes))})..."
    )
    ppo_opt = adam_init(params)
    ppo_step = make_ppo_step(
        env_groups=env_groups,
        group_sizes=group_sizes,
        rollout_steps=args.rollout_steps,
        total_iterations=args.iterations,
        ppo_epochs=args.ppo_epochs,
        num_minibatches=args.minibatches,
        gamma=1.0,
        gae_lambda=0.98,
        lr=args.lr,
    )

    best_hard_ema = float("inf")
    best_params = params
    hard_ema = None

    for it in range(1, args.iterations + 1):
        if (
            args.opponent_pool == "mixed"
            and args.selfplay_update_every > 0
            and it > 1
            and (it - 1) % args.selfplay_update_every == 0
        ):
            opp_params = jax.tree.map(jnp.array, params)

        (
            params,
            ppo_opt,
            group_states,
            group_obs,
            key,
            all_pen,
            hard_pen,
            deals_cnt,
            losses,
        ) = ppo_step(params, ppo_opt, opp_params, group_states, group_obs, key)

        all_val = float(all_pen)
        hard_val = float(hard_pen)
        hard_ema = hard_val if hard_ema is None else 0.9 * hard_ema + 0.1 * hard_val
        if it >= max(10, args.iterations // 4) and hard_ema < best_hard_ema:
            best_hard_ema = hard_ema
            best_params = params

        if it == 1 or it % 20 == 0 or it == args.iterations:
            elapsed = time.perf_counter() - start_time
            tot_loss, pg_loss, vf_loss, ent = (float(x) for x in losses)
            print(
                f"  Iter {it:4d}/{args.iterations} | "
                f"vsHard: {hard_val:5.2f} (EMA: {hard_ema:5.2f}) | "
                f"PoolAvg: {all_val:5.2f} | Deals: {int(deals_cnt):4d} | "
                f"Loss: {tot_loss:6.3f} (VF: {vf_loss:5.3f}, Ent: {ent:5.3f}) | "
                f"Time: {elapsed:6.1f}s"
            )

    # ------------------------------------------------------------------
    # Stage 3: Export & League Evaluation
    # ------------------------------------------------------------------
    export_params = best_params if best_hard_ema < float("inf") else params
    policy_fn = make_exportable_policy(export_params)
    out_path = Path(args.output_dir)
    entry = heart.save_submission(
        policy_fn,
        out_path,
        name=args.name,
        description=args.description,
    )
    print(
        f"\n[Export Success] Saved to {out_path}:\n"
        f"  - Size:  {entry.size_bytes:,} bytes (limit: 8,388,608 bytes)\n"
        f"  - FLOPs: {entry.flops_per_decision:,.0f} flops/decision (limit: 5,000,000)"
    )

    if args.eval_league:
        print(
            "\n[Stage 3: League Evaluation] Running league against rule-hard/medium/easy, "
            "custom-heuristic, and calmdown-zye..."
        )
        entries = [
            entry,
            make_rule_submission("hard"),
            make_rule_submission("medium"),
            make_rule_submission("easy"),
            make_custom_heuristic_submission(),
        ]
        calmdown_bin = Path("submissions/calmdown-zye/entry.bin")
        if calmdown_bin.exists():
            entries.append(
                heart.load_submission(calmdown_bin.read_bytes(), "calmdown-zye")
            )
        standings = heart.run_league(entries, lineups=128, rounds=4, seed=0)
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
