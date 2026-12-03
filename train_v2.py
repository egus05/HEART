"""HEART (classic-v0) Unified Flagship Trainer (v2):
Slot Self-Attention (Set Transformer) + BC Warm-Start + Centralized Dual Critic
+ KL-Regularized / Adaptive-Entropy PPO + Multi-Snapshot League Pool.

Unifies the best of both Proposal Tracks (Track A: Slot-Equivariant PPO &
Track B: BC Warm-Start + Omniscient Centralized Critic) with all stabilization
techniques from the project proposal:
  1. Actor: Global MLP (378 -> 256 -> 192) + Slot Self-Attention (Multi-Head
     Set Transformer over 13 hand slots) + Factored Pass Head (286 combos).
     Strictly uses ONLY private observations; exported cleanly via `jax.export`.
  2. Critic (Training-Only, 0 FLOPs at inference):
     Supports `--critic-mode dual|central|local`.
     Centralized Critic receives private features + relative opponents' actual
     hands (3x52) and opponents' received pass cards (3x52) from `state`.
     Dual mode blends `0.5 * V_local + 0.5 * V_omni` to cut variance without
     information-leakage credit-assignment collapse.
  3. Stabilization & Exploration:
     - Stage 1: Behavioral Cloning (BC) warm-start (`--bc-steps`)
     - Critic Warmup (`--critic-warmup 20` iters with Actor frozen)
     - BC KL anchor `KL(pi || pi_BC)` annealed `0.1 -> 0.0` over 200 iters
     - PPO KL early stopping (`approx_kl > 0.02` skips remaining epochs)
     - Adaptive Play Entropy (`ent_coef_play` doubles if play entropy < 0.3 nat)
     - Separate Pass / Play Advantage normalization & Pass loss weighting
     - Moon-shot attempt rate & greedy (`argmax`) periodic evaluation tracking
  4. Diverse League Opponent Pool (all active simultaneously):
     - `rule-hard` (37.5%), `rule-medium` (12.5%), `rule-easy` (12.5%),
       `custom-heuristic` (12.5%, Moon-Shooter), and `self-play` (25%, rotating
       across a ring buffer of past checkpoints saved every 50 iterations).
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
    ClassicObservation,
    ClassicState,
    observe_classic,
)
from heart.classic_single_agent import ClassicSingleAgentObservation


# ---------------------------------------------------------------------------
# 1. Custom JAX Heuristic Opponent (Moon-Shooting + Aggressive Void Control)
# ---------------------------------------------------------------------------


def custom_heuristic_pass(obs: ClassicObservation, key: jax.Array) -> jax.Array:
    hand_cards = jnp.nonzero(obs.game.hand, size=HAND_SIZE, fill_value=0)[0]
    ranks = CARD_RANKS[hand_cards].astype(jnp.float32)
    suits = CARD_SUITS[hand_cards]
    combos = PASS_COMBINATIONS.astype(jnp.int32)

    high_cards = jnp.sum(ranks >= 10.0)
    heart_cnt = jnp.sum(suits == HEARTS)
    moon_hand = (high_cards >= 6) & (heart_cnt >= 5)

    spade_cnt = jnp.sum(suits == SPADES)
    owns_qs = obs.game.hand[QUEEN_OF_SPADES]
    qs_exposed = owns_qs & (spade_cnt <= 4)

    danger = ranks * 1.2
    danger += jnp.where(
        hand_cards == QUEEN_OF_SPADES, jnp.where(qs_exposed, 65.0, -35.0), 0.0
    )
    danger += jnp.where((suits == SPADES) & (ranks >= 11), 28.0, 0.0)
    danger += jnp.where(suits == HEARTS, 4.0 + ranks * 0.6, 0.0)

    moon_danger = (12.0 - ranks) * 1.5 + jnp.where(suits == HEARTS, -10.0, 0.0)
    card_score = jnp.where(moon_hand, moon_danger, danger)

    selected_suits = suits[combos]
    logits = jnp.sum(card_score[combos], axis=1)

    suit_counts = jnp.bincount(suits, length=NUM_SUITS)
    selected_counts = jnp.stack(
        [jnp.sum(selected_suits == s, axis=1) for s in range(NUM_SUITS)], axis=1
    )
    creates_void = (suit_counts[None, :] > 0) & (
        selected_counts == suit_counts[None, :]
    )
    logits += 18.0 * creates_void[:, DIAMONDS]
    logits += 14.0 * creates_void[:, CLUBS] * (~obs.game.hand[TWO_OF_CLUBS])

    needs_cover = (~moon_hand) & (owns_qs | jnp.any((suits == SPADES) & (ranks >= 11)))
    low_spades = jnp.sum(
        (selected_suits == SPADES) & (CARD_RANKS[hand_cards][combos] <= 8), axis=1
    )
    logits -= jnp.where(needs_cover, 10.0 * low_spades, 0.0)

    logits += jax.random.uniform(key, (NUM_PASS_ACTIONS,), maxval=1e-3)
    masked = jnp.where(obs.pass_action_mask, logits, -jnp.inf)
    return jnp.argmax(masked).astype(jnp.int32)


def custom_heuristic_play(obs: ClassicObservation, key: jax.Array) -> jax.Array:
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

    penalties = game.penalties.astype(jnp.float32)
    my_pts = penalties[me]
    other_pts = jnp.sum(penalties) - my_pts
    my_high_cnt = jnp.sum(game.hand & (CARD_RANKS >= 10))
    moon_attempt = (other_pts == 0.0) & (
        (my_pts >= 8.0) | ((game.trick_index <= 3) & (my_high_cnt >= 6))
    )

    suit_lens = jnp.array(
        [jnp.sum(game.hand & (CARD_SUITS == s)) for s in range(NUM_SUITS)]
    )
    card_suit_len = suit_lens[CARD_SUITS].astype(jnp.float32)
    queen_seen = jnp.any(game.trick_history == QUEEN_OF_SPADES) | jnp.any(
        curr == QUEEN_OF_SPADES
    )
    spade_flush = (
        (~queen_seen)
        & (~game.hand[QUEEN_OF_SPADES])
        & (CARD_SUITS == SPADES)
        & (CARD_RANKS <= 9)
    )

    def_lead = (
        -ranks * 2.0
        - card_suit_len * 1.5
        + jnp.where(spade_flush, 40.0 + ranks, 0.0)
    )
    forced_win = jnp.where(
        (game.trick_position == 3) & (~table_pts),
        200.0 + ranks,
        -ranks,
    )
    def_follow = jnp.where(
        can_lose, jnp.where(losing, 150.0 + ranks, -100.0), forced_win
    )
    def_follow = jnp.where(game.trick_index == 0, 250.0 + ranks, def_follow)

    def_discard = ranks * 2.0
    def_discard += jnp.where(CARD_SUITS == HEARTS, 120.0 + ranks * 2.0, 0.0)
    def_discard += jnp.where(
        (~queen_seen) & (CARD_SUITS == SPADES) & (CARD_RANKS >= 11),
        220.0 + ranks,
        0.0,
    )
    def_discard += jnp.where(cards == QUEEN_OF_SPADES, 400.0, 0.0)
    def_scores = jnp.where(
        leading, def_lead, jnp.where(can_follow, def_follow, def_discard)
    )

    moon_lead = ranks * 3.0 + jnp.where(CARD_SUITS == HEARTS, 20.0, 0.0)
    moon_follow = jnp.where(winning, 200.0 + ranks, -ranks)
    moon_discard = -ranks * 2.0 - jnp.where(POINT_CARD_MASK, 300.0, 0.0)
    moon_scores = jnp.where(
        leading, moon_lead, jnp.where(can_follow, moon_follow, moon_discard)
    )

    scores = jnp.where(moon_attempt, moon_scores, def_scores)
    scores += jax.random.uniform(key, (NUM_CARDS,), maxval=1e-3)
    masked = jnp.where(game.action_mask, scores, -jnp.inf)
    return jnp.argmax(masked).astype(jnp.int32)


# ---------------------------------------------------------------------------
# 2. Feature Extraction (Private Actor Features + Omniscient Critic Features)
# ---------------------------------------------------------------------------


class ExtractedFeatures(NamedTuple):
    global_feat: jax.Array  # [B, 378]
    play_slot_feat: jax.Array  # [B, 13, 18]
    pass_slot_feat: jax.Array  # [B, 13, 18]
    pass_combo_feat: jax.Array  # [B, 286, 4]
    play_slot_valid: jax.Array  # [B, 13] bool


def _extract_single_features(obs: ClassicSingleAgentObservation) -> ExtractedFeatures:
    """Strictly private, seat-canonicalized features (378 + 13x18 + 286x4)."""
    game = obs.match.game
    me = game.player.astype(jnp.int32)
    rel_seats = (me + jnp.arange(NUM_PLAYERS, dtype=jnp.int32)) % NUM_PLAYERS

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

    # 4x4 Void Matrix (history + current trick + exact self voids)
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
    prev_winners = jnp.clip(
        game.trick_winners[:-1].astype(jnp.int32), 0, NUM_PLAYERS - 1
    )
    trick_leaders = jnp.concatenate([t0_leader[None], prev_winners], axis=0)

    pos_offsets = jnp.arange(NUM_PLAYERS, dtype=jnp.int32)[None, :]
    hist_seats = (trick_leaders[:, None] + pos_offsets) % NUM_PLAYERS
    hist_cards = game.trick_history
    hist_played = hist_cards >= 0
    safe_hist_cards = jnp.clip(hist_cards.astype(jnp.int32), 0, NUM_CARDS - 1)
    hist_suits = CARD_SUITS[safe_hist_cards]
    hist_led_suits = hist_suits[:, 0:1]
    hist_showed_void = hist_played & (hist_suits != hist_led_suits)

    curr_seats = (
        game.leader.astype(jnp.int32) + jnp.arange(NUM_PLAYERS, dtype=jnp.int32)
    ) % NUM_PLAYERS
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

        matches_led = (has_led_card & (suits == curr_led_suit)).astype(jnp.float32)[
            :, None
        ]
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
        my_same_suit_cnt = (
            jnp.sum(same_suit_mat * my_hand[None, :], axis=1) / 13.0
        )[:, None]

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
    creates_void = (suit_counts[None, :] > 0) & (
        selected_suit_counts == suit_counts[None, :]
    )
    creates_minor_void = (
        creates_void[:, DIAMONDS]
        | (creates_void[:, CLUBS] & (~my_hand[TWO_OF_CLUBS].astype(jnp.bool_)))
    ).astype(jnp.float32)[:, None]
    any_void = jnp.any(creates_void, axis=1).astype(jnp.float32)[:, None]
    low_spades_passed = (
        jnp.sum((combo_suits == SPADES) & (combo_ranks <= 9.0), axis=1).astype(
            jnp.float32
        )[:, None]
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
        play_slot_valid=(obs.play_hand_cards >= 0),
    )


extract_features_batch = jax.vmap(_extract_single_features)


def _extract_omni_single(match: ClassicState, learner_seat: jax.Array) -> jax.Array:
    """Training-only omniscient features for Centralized Critic (312 dims).

    Contains relative opponents' (left, across, right) actual hands (3x52 = 156)
    and opponents' received pass cards (3x52 = 156). NEVER fed to the Actor!
    """
    opp_seats = (learner_seat + jnp.array([1, 2, 3], dtype=jnp.int32)) % NUM_PLAYERS
    opp_hands = match.game.hands[opp_seats].astype(jnp.float32).reshape(-1)  # (156,)

    def _cards_to_multihot(ids3: jax.Array) -> jax.Array:
        valid = ids3 >= 0
        safe = jnp.clip(ids3.astype(jnp.int32), 0, NUM_CARDS - 1)
        return (
            jnp.zeros((NUM_CARDS,), dtype=jnp.float32)
            .at[safe]
            .max(valid.astype(jnp.float32))
        )

    opp_rcvd = jax.vmap(_cards_to_multihot)(match.cards_received[opp_seats]).reshape(
        -1
    )  # (156,)
    return jnp.concatenate([opp_hands, opp_rcvd], axis=0)  # (312,)


# ---------------------------------------------------------------------------
# 3. Slot Self-Attention Actor & Asymmetric Dual Critic (Pure JAX)
# ---------------------------------------------------------------------------


def _init_linear(key, in_d: int, out_d: int, scale: float = 1.0) -> dict:
    return {
        "w": jax.random.normal(key, (in_d, out_d), dtype=jnp.float32)
        * (scale / jnp.sqrt(float(in_d))),
        "b": jnp.zeros((out_d,), dtype=jnp.float32),
    }


def _init_ln(dim: int) -> dict:
    return {
        "g": jnp.ones((dim,), dtype=jnp.float32),
        "b": jnp.zeros((dim,), dtype=jnp.float32),
    }


def _init_attn_block(key, dim: int) -> dict:
    ks = jax.random.split(key, 6)
    return {
        "ln1": _init_ln(dim),
        "qkv": _init_linear(ks[0], dim, dim * 3, scale=1.0),
        "proj": _init_linear(ks[1], dim, dim, scale=0.5),
        "ln2": _init_ln(dim),
        "ff1": _init_linear(ks[2], dim, dim * 2, scale=jnp.sqrt(2.0)),
        "ff2": _init_linear(ks[3], dim * 2, dim, scale=0.5),
    }


def init_params(
    key: jax.Array,
    hidden_dim: int = 384,
    trunk_out_dim: int = 256,
    slot_dim: int = 64,
    num_attn_layers: int = 2,
) -> dict:
    """Initialize separated `actor` and `critic` parameter subtrees."""
    k_act, k_crt = jax.random.split(key)
    ka = jax.random.split(k_act, 14 + 2 * num_attn_layers)
    kc = jax.random.split(k_crt, 8)

    d_global = 378
    d_omni = 312
    d_slot = 18
    d_combo = 4

    actor = {
        # Global trunk (378 -> hidden_dim -> trunk_out_dim)
        "g_fc1": _init_linear(ka[0], d_global, hidden_dim, scale=jnp.sqrt(2.0)),
        "g_ln1": _init_ln(hidden_dim),
        "g_fc2": _init_linear(ka[1], hidden_dim, trunk_out_dim, scale=jnp.sqrt(2.0)),
        "g_ln2": _init_ln(trunk_out_dim),
        # Multi-Layer Slot Self-Attention Play Head (13 tokens x slot_dim, 4 heads)
        "play_ctx": _init_linear(ka[2], trunk_out_dim, slot_dim, scale=jnp.sqrt(2.0)),
        "play_slot_in": _init_linear(ka[3], d_slot, slot_dim, scale=jnp.sqrt(2.0)),
        "play_attn_layers": tuple(
            _init_attn_block(ka[14 + i], slot_dim) for i in range(num_attn_layers)
        ),
        "play_out1": _init_linear(ka[5], slot_dim * 2, slot_dim, scale=jnp.sqrt(2.0)),
        "play_out2": _init_linear(ka[6], slot_dim, 1, scale=0.01),
        # Multi-Layer Slot Self-Attention Pass Head (13 tokens x slot_dim -> 286 combos)
        "pass_ctx": _init_linear(ka[7], trunk_out_dim, slot_dim, scale=jnp.sqrt(2.0)),
        "pass_slot_in": _init_linear(ka[8], d_slot, slot_dim, scale=jnp.sqrt(2.0)),
        "pass_attn_layers": tuple(
            _init_attn_block(ka[14 + num_attn_layers + i], slot_dim)
            for i in range(num_attn_layers)
        ),
        "pass_slot_emb": _init_linear(ka[10], slot_dim, 24, scale=jnp.sqrt(2.0)),
        "pass_slot_score": _init_linear(ka[11], 24, 1, scale=0.05),
        "pass_combo_w": _init_linear(ka[12], 24 + d_combo, 1, scale=0.05),
    }

    # Scaled Training-only Critic subtree (NEVER exported into entry.bin -> 0 FLOPs at eval!)
    critic = {
        # Local Value Network V_local(o): 378 -> 512 -> 256 -> 1
        "vl_fc1": _init_linear(kc[0], d_global, 512, scale=jnp.sqrt(2.0)),
        "vl_fc2": _init_linear(kc[1], 512, 256, scale=jnp.sqrt(2.0)),
        "vl_out": _init_linear(kc[2], 256, 1, scale=0.1),
        # Centralized Omniscient Value Network V_omni(o, s_omni): (378+312) -> 512 -> 256 -> 1
        "vo_fc1": _init_linear(kc[3], d_global + d_omni, 512, scale=jnp.sqrt(2.0)),
        "vo_fc2": _init_linear(kc[4], 512, 256, scale=jnp.sqrt(2.0)),
        "vo_out": _init_linear(kc[5], 256, 1, scale=0.1),
    }

    return {"actor": actor, "critic": critic}


def _linear(x: jax.Array, layer: dict) -> jax.Array:
    return x @ layer["w"] + layer["b"]


def _layer_norm(x: jax.Array, ln: dict, eps: float = 1e-5) -> jax.Array:
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
    return (x - mean) * jax.lax.rsqrt(var + eps) * ln["g"] + ln["b"]


def _self_attention_block(
    x: jax.Array, valid_mask: jax.Array, blk: dict, num_heads: int = 4
) -> jax.Array:
    """Pre-LN Multi-Head Self-Attention + FFN over 13 card slots.

    x: [B, 13, D], valid_mask: [B, 13] bool
    """
    bsz, seq_len, dim = x.shape
    head_dim = dim // num_heads

    h = _layer_norm(x, blk["ln1"])
    qkv = _linear(h, blk["qkv"]).reshape((bsz, seq_len, 3, num_heads, head_dim))
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # [B, 13, H, Dh]

    scores = jnp.einsum("bshd,bthd->bhst", q, k) / jnp.sqrt(float(head_dim))
    # Allow attending to valid slots + self diagonal (prevents all -inf rows)
    eye = jnp.eye(seq_len, dtype=jnp.bool_)[None, None, :, :]
    key_mask = valid_mask[:, None, None, :] | eye
    scores = jnp.where(key_mask, scores, -1e9)
    attn = jax.nn.softmax(scores, axis=-1)
    out = jnp.einsum("bhst,bthd->bshd", attn, v).reshape((bsz, seq_len, dim))
    x = x + _linear(out, blk["proj"])

    h2 = _layer_norm(x, blk["ln2"])
    ff = _linear(jax.nn.silu(_linear(h2, blk["ff1"])), blk["ff2"])
    return x + ff


def forward_actor_from_features(
    actor_params: dict, feats: ExtractedFeatures
) -> tuple[jax.Array, jax.Array]:
    """Actor forward pass using ONLY private features -> (pass_logits[B, 286], play_logits[B, 13])."""
    g = jax.nn.silu(
        _layer_norm(_linear(feats.global_feat, actor_params["g_fc1"]), actor_params["g_ln1"])
    )
    g = jax.nn.silu(
        _layer_norm(_linear(g, actor_params["g_fc2"]), actor_params["g_ln2"])
    )

    # --- Play Head with Multi-Layer Slot Self-Attention ---
    play_ctx = _linear(g, actor_params["play_ctx"])[:, None, :]  # [B, 1, S]
    play_s = jax.nn.silu(
        _linear(feats.play_slot_feat, actor_params["play_slot_in"]) + play_ctx
    )
    for blk in actor_params["play_attn_layers"]:
        play_s = _self_attention_block(play_s, feats.play_slot_valid, blk, num_heads=4)
    # Masked mean pool over remaining valid hand slots
    valid_f = feats.play_slot_valid.astype(jnp.float32)[:, :, None]
    hand_summary = jnp.sum(play_s * valid_f, axis=1, keepdims=True) / jnp.maximum(
        jnp.sum(valid_f, axis=1, keepdims=True), 1.0
    )
    play_cat = jnp.concatenate(
        [play_s, jnp.broadcast_to(hand_summary, play_s.shape)], axis=-1
    )
    play_h = jax.nn.silu(_linear(play_cat, actor_params["play_out1"]))
    play_logits = _linear(play_h, actor_params["play_out2"]).squeeze(-1)  # [B, 13]

    # --- Pass Head with Multi-Layer Slot Self-Attention ---
    pass_ctx = _linear(g, actor_params["pass_ctx"])[:, None, :]
    pass_s = jax.nn.silu(
        _linear(feats.pass_slot_feat, actor_params["pass_slot_in"]) + pass_ctx
    )
    all_valid = jnp.ones_like(feats.play_slot_valid)
    for blk in actor_params["pass_attn_layers"]:
        pass_s = _self_attention_block(pass_s, all_valid, blk, num_heads=4)
    pass_emb = jax.nn.silu(_linear(pass_s, actor_params["pass_slot_emb"]))  # [B, 13, 24]
    slot_danger = _linear(pass_emb, actor_params["pass_slot_score"]).squeeze(-1)

    combos = PASS_COMBINATIONS.astype(jnp.int32)
    base_triple = jnp.sum(slot_danger[:, combos], axis=-1)
    triple_emb_sum = jnp.sum(pass_emb[:, combos, :], axis=2)
    combo_in = jnp.concatenate(
        [jax.nn.tanh(triple_emb_sum), feats.pass_combo_feat], axis=-1
    )
    combo_bonus = _linear(combo_in, actor_params["pass_combo_w"]).squeeze(-1)
    pass_logits = base_triple + combo_bonus  # [B, 286]

    return pass_logits, play_logits


def forward_actor(
    actor_params: dict, obs: ClassicSingleAgentObservation
) -> tuple[jax.Array, jax.Array]:
    return forward_actor_from_features(actor_params, extract_features_batch(obs))


def forward_actor_single(
    actor_params: dict, obs: ClassicSingleAgentObservation
) -> tuple[jax.Array, jax.Array]:
    feats = jax.tree.map(lambda x: x[None, ...], _extract_single_features(obs))
    p_l, pl_l = forward_actor_from_features(actor_params, feats)
    return p_l[0], pl_l[0]


def forward_critic(
    critic_params: dict,
    global_feat: jax.Array,
    omni_feat: jax.Array,
    critic_mode: str = "dual",
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return (v_used, v_local, v_omni) for training-only value estimation."""
    hl = jax.nn.silu(_linear(global_feat, critic_params["vl_fc1"]))
    hl = jax.nn.silu(_linear(hl, critic_params["vl_fc2"]))
    v_local = _linear(hl, critic_params["vl_out"]).squeeze(-1)

    omni_in = jnp.concatenate([global_feat, omni_feat], axis=-1)
    ho = jax.nn.silu(_linear(omni_in, critic_params["vo_fc1"]))
    ho = jax.nn.silu(_linear(ho, critic_params["vo_fc2"]))
    v_omni = _linear(ho, critic_params["vo_out"]).squeeze(-1)

    if critic_mode == "local":
        v_used = v_local
    elif critic_mode == "central":
        v_used = v_omni
    else:
        # Dual Critic: blends local and omniscient value to cut variance without
        # erasing Actor credit assignment on hidden-card traps.
        v_used = 0.5 * v_local + 0.5 * v_omni
    return v_used, v_local, v_omni


def make_exportable_policy(actor_params: dict):
    """Export ONLY the Actor (no Critic, no omniscient inputs) for leaderboard."""

    def policy(observation: ClassicSingleAgentObservation):
        pass_logits, play_logits = forward_actor(actor_params, observation)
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
# 5. Unified League Environment Pool (Returns Private Obs + Omniscient State)
# ---------------------------------------------------------------------------


class PoolEnvState(NamedTuple):
    match: ClassicState
    pass_hands: jax.Array  # (4, 13) int8
    play_hands: jax.Array  # (4, 13) int8
    opp_key: jax.Array
    learner_seat: jax.Array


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
    """Create JIT/vmap reset & step for `rule-hard|rule-medium|rule-easy|custom-heuristic|self-play`."""
    core = ClassicEnv()
    rule_pass = (
        make_rule_pass_policy(opp_kind.split("-")[1])
        if opp_kind.startswith("rule-")
        else None
    )
    rule_play = (
        make_rule_policy(opp_kind.split("-")[1])
        if opp_kind.startswith("rule-")
        else None
    )

    def _choose_opp_action(
        match: ClassicState,
        pass_hands: jax.Array,
        play_hands: jax.Array,
        key: jax.Array,
        opp_actor_params: dict,
    ) -> jax.Array:
        seat = match.active_player.astype(jnp.int32)
        c_obs = observe_classic(match, seat)

        if opp_kind.startswith("rule-"):
            return jax.lax.cond(
                match.phase == PASS,
                lambda _: rule_pass(c_obs, key),
                lambda _: rule_play(c_obs.game, key),
                operand=None,
            )
        if opp_kind == "custom-heuristic":
            return jax.lax.cond(
                match.phase == PASS,
                lambda _: custom_heuristic_pass(c_obs, key),
                lambda _: custom_heuristic_play(c_obs, key),
                operand=None,
            )
        # self-play: run frozen Actor snapshot `opp_actor_params`
        s_obs = _seat_obs(match, seat, pass_hands, play_hands)
        pass_l, play_l = forward_actor_single(opp_actor_params, s_obs)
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
        opp_actor_params: dict,
        total_reward: jax.Array,
        deal_completed: jax.Array,
        shot_moon_by_me: jax.Array,
    ):
        def cond(carry):
            m = carry[0]
            return (~m.terminated) & (m.active_player != learner_seat)

        def body(carry):
            m, ph, plh, k, rew, dc, sm = carry
            k, act_k = jax.random.split(k)
            act = _choose_opp_action(m, ph, plh, act_k, opp_actor_params)
            nm, _, step_r, _, info = core.step(m, act)
            nph, nplh = _sync_all_hands(m, nm, ph, plh)
            my_moon = info.deal_completed & (info.moon_shooter == learner_seat)
            return (
                nm,
                nph,
                nplh,
                k,
                rew + step_r[learner_seat],
                dc | info.deal_completed,
                sm | my_moon,
            )

        return jax.lax.while_loop(
            cond,
            body,
            (
                match,
                pass_hands,
                play_hands,
                opp_key,
                total_reward,
                deal_completed,
                shot_moon_by_me,
            ),
        )

    def reset(
        key: jax.Array, learner_seat: jax.Array, opp_actor_params: dict
    ) -> tuple[PoolEnvState, ClassicSingleAgentObservation, jax.Array]:
        m_key, o_key = jax.random.split(key)
        match, _ = core.reset(m_key)
        hands = _all_seat_slots(match)
        match, ph, plh, o_key, _, _, _ = _advance(
            match,
            hands,
            hands,
            learner_seat,
            o_key,
            opp_actor_params,
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(False),
            jnp.asarray(False),
        )
        state = PoolEnvState(match, ph, plh, o_key, learner_seat)
        return (
            state,
            _seat_obs(match, learner_seat, ph, plh),
            _extract_omni_single(match, learner_seat),
        )

    def step(
        state: PoolEnvState,
        action: jax.Array,
        opp_actor_params: dict,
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
        my_moon0 = info.deal_completed & (info.moon_shooter == seat)
        nm, nph, nplh, nkey, total_r, deal_done, shot_moon = _advance(
            nm,
            nph,
            nplh,
            seat,
            state.opp_key,
            opp_actor_params,
            step_r[seat],
            info.deal_completed,
            my_moon0,
        )
        terminated = nm.terminated
        next_state = PoolEnvState(nm, nph, nplh, nkey, seat)
        next_obs = _seat_obs(nm, seat, nph, nplh)
        next_omni = _extract_omni_single(nm, seat)

        fresh_state, fresh_obs, fresh_omni = reset(reset_key, seat, opp_actor_params)
        final_state = jax.tree.map(
            lambda f, n: jnp.where(terminated, f, n), fresh_state, next_state
        )
        final_obs = jax.tree.map(
            lambda f, n: jnp.where(terminated, f, n), fresh_obs, next_obs
        )
        final_omni = jnp.where(terminated, fresh_omni, next_omni)
        return (
            final_state,
            final_obs,
            final_omni,
            total_r,
            deal_done | terminated,
            deal_done,
            shot_moon,
        )

    return reset, step


# ---------------------------------------------------------------------------
# 6. Stage 1: Behavioral Cloning (BC) Warm-Start (Trains Actor Only)
# ---------------------------------------------------------------------------


def make_bc_step(env_groups: tuple, bc_rollout_steps: int = 28, bc_lr: float = 1e-3):
    hard_pass = make_rule_pass_policy("hard")
    hard_play = make_rule_policy("hard")

    def _teacher_action(
        obs: ClassicSingleAgentObservation, key: jax.Array, use_custom: bool
    ):
        if use_custom:
            p_act = custom_heuristic_pass(obs.match, key)
            c_act = custom_heuristic_play(obs.match, key)
        else:
            p_act = hard_pass(obs.match, key)
            c_act = hard_play(obs.match.game, key)
        slot_act = jnp.argmax(obs.play_hand_cards == c_act).astype(jnp.int32)
        return jnp.where(obs.match.phase == PASS, p_act, slot_act)

    @jax.jit
    def bc_iteration(
        actor_params, opt_state, group_states, group_obs, group_omni, rng_key
    ):
        def collect_body(carry, _):
            g_st, g_ob, g_om, key = carry
            key, t_key, r_key = jax.random.split(key, 3)

            obs_list, act_list, pass_list = [], [], []
            next_st, next_ob, next_om = [], [], []
            for idx, ((_, step_fn), st, ob) in enumerate(zip(env_groups, g_st, g_ob)):
                n_env = ob.play_hand_cards.shape[0]
                t_keys = jax.random.split(jax.random.fold_in(t_key, idx), n_env)
                r_keys = jax.random.split(jax.random.fold_in(r_key, idx), n_env)
                use_custom = (idx % 2) == 1
                t_acts = jax.vmap(lambda o, k: _teacher_action(o, k, use_custom))(
                    ob, t_keys
                )
                ns, no, nom, _, _, _, _ = jax.vmap(
                    lambda s, a, rk: step_fn(s, a, actor_params, rk)
                )(st, t_acts, r_keys)
                next_st.append(ns)
                next_ob.append(no)
                next_om.append(nom)
                obs_list.append(ob)
                act_list.append(t_acts)
                pass_list.append(ob.match.phase == PASS)

            return (tuple(next_st), tuple(next_ob), tuple(next_om), key), (
                jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *obs_list),
                jnp.concatenate(act_list, axis=0),
                jnp.concatenate(pass_list, axis=0),
            )

        (group_states, group_obs, group_omni, rng_key), (
            all_obs,
            all_act,
            all_pass,
        ) = jax.lax.scan(
            collect_body,
            (group_states, group_obs, group_omni, rng_key),
            None,
            length=bc_rollout_steps,
        )

        total_samples = all_act.size
        flat_obs = jax.tree.map(
            lambda x: x.reshape((total_samples, *x.shape[2:])), all_obs
        )
        flat_act = all_act.reshape((total_samples,))
        flat_pass = all_pass.reshape((total_samples,))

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
                    pass_l, play_l = forward_actor(weights, mb_o)
                    pass_lp = jax.nn.log_softmax(
                        jnp.where(mb_o.pass_action_mask, pass_l, -1e9), axis=-1
                    )
                    play_lp = jax.nn.log_softmax(
                        jnp.where(mb_o.play_action_mask, play_l, -1e9), axis=-1
                    )
                    safe_play_a = jnp.clip(mb_a, 0, HAND_SIZE - 1)
                    nll_pass = -jnp.take_along_axis(
                        pass_lp, mb_a[:, None], axis=-1
                    ).squeeze(-1)
                    nll_play = -jnp.take_along_axis(
                        play_lp, safe_play_a[:, None], axis=-1
                    ).squeeze(-1)
                    loss = jnp.mean(jnp.where(mb_p, nll_pass, nll_play))

                    pred_pass = jnp.argmax(
                        jnp.where(mb_o.pass_action_mask, pass_l, -1e9), axis=-1
                    )
                    pred_play = jnp.argmax(
                        jnp.where(mb_o.play_action_mask, play_l, -1e9), axis=-1
                    )
                    acc = jnp.mean(
                        jnp.where(mb_p, pred_pass == mb_a, pred_play == safe_play_a)
                    )
                    return loss, acc

                (loss, acc), grads = jax.value_and_grad(ce_loss, has_aux=True)(w)
                w, o_st = adam_update(w, grads, o_st, lr=bc_lr)
                return (w, o_st), (loss, acc)

            (p, opt), (losses, accs) = jax.lax.scan(mb_step, (p, opt), mb_idxs)
            return (p, opt, key), (jnp.mean(losses), jnp.mean(accs))

        (actor_params, opt_state, rng_key), (losses, accs) = jax.lax.scan(
            bc_epoch, (actor_params, opt_state, rng_key), None, length=2
        )
        return (
            actor_params,
            opt_state,
            group_states,
            group_obs,
            group_omni,
            rng_key,
            jnp.mean(losses),
            jnp.mean(accs),
        )

    return bc_iteration


# ---------------------------------------------------------------------------
# 7. Stage 2: Stabilized Dual-Critic PPO + KL Anchor + Adaptive Entropy
# ---------------------------------------------------------------------------


class Transition(NamedTuple):
    obs: ClassicSingleAgentObservation
    omni: jax.Array
    action: jax.Array
    log_prob: jax.Array
    v_used: jax.Array
    v_local: jax.Array
    v_omni: jax.Array
    reward: jax.Array
    done: jax.Array
    is_pass: jax.Array


def make_ppo_step(
    env_groups: tuple,
    group_sizes: tuple[int, ...],
    rollout_steps: int,
    critic_mode: str = "dual",
    ppo_epochs: int = 4,
    num_minibatches: int = 8,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef_play: float = 0.01,
    ent_coef_pass: float = 0.005,
    pass_loss_weight: float = 1.5,
    target_kl: float = 0.02,
):
    total_envs = sum(group_sizes)
    batch_size = total_envs * rollout_steps
    minibatch_size = batch_size // num_minibatches

    offsets = []
    cur = 0
    for sz in group_sizes:
        offsets.append((cur, cur + sz))
        cur += sz

    def _masked_dist(logits: jax.Array, mask: jax.Array):
        masked = jnp.where(mask, logits, -1e9)
        logp = jax.nn.log_softmax(masked, axis=-1)
        probs = jnp.where(mask, jnp.exp(logp), 0.0)
        ent = -jnp.sum(probs * jnp.where(mask, logp, 0.0), axis=-1)
        return masked, logp, probs, ent

    @jax.jit
    def train_iteration(
        params,
        opt_state,
        bc_actor_params,
        opp_actor_params,
        group_states,
        group_obs,
        group_omni,
        rng_key,
        curr_lr,
        kl_bc_coef,
        freeze_actor,
    ):
        # 1. Parallel rollout across all opponent pool groups
        def rollout_body(carry, _):
            g_st, g_ob, g_om, key = carry
            key, act_key, reset_key = jax.random.split(key, 3)

            flat_obs = jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *g_ob)
            flat_omni = jnp.concatenate(g_om, axis=0)
            feats = extract_features_batch(flat_obs)

            pass_logits, play_logits = forward_actor_from_features(
                params["actor"], feats
            )
            v_used, v_local, v_omni = forward_critic(
                params["critic"], feats.global_feat, flat_omni, critic_mode
            )

            is_pass = flat_obs.match.phase == PASS
            masked_pass, pass_logp, _, _ = _masked_dist(
                pass_logits, flat_obs.pass_action_mask
            )
            masked_play, play_logp, _, play_ent = _masked_dist(
                play_logits, flat_obs.play_action_mask
            )

            pass_act = jax.random.categorical(act_key, masked_pass, axis=-1)
            play_act = jax.random.categorical(act_key, masked_play, axis=-1)
            actions = jnp.where(is_pass, pass_act, play_act).astype(jnp.int32)

            chosen_pass_lp = jnp.take_along_axis(
                pass_logp, pass_act[:, None], axis=-1
            ).squeeze(-1)
            chosen_play_lp = jnp.take_along_axis(
                play_logp, play_act[:, None], axis=-1
            ).squeeze(-1)
            log_probs = jnp.where(is_pass, chosen_pass_lp, chosen_play_lp)

            next_st, next_ob, next_om = [], [], []
            rew_l, done_l, deal_l, moon_l = [], [], [], []
            for g_idx, ((_, step_fn), st, (lo, hi)) in enumerate(
                zip(env_groups, g_st, offsets)
            ):
                g_acts = actions[lo:hi]
                r_keys = jax.random.split(
                    jax.random.fold_in(reset_key, g_idx), hi - lo
                )
                ns, no, nom, rw, dn, dl, sm = jax.vmap(
                    lambda s, a, rk: step_fn(s, a, opp_actor_params, rk)
                )(st, g_acts, r_keys)
                next_st.append(ns)
                next_ob.append(no)
                next_om.append(nom)
                rew_l.append(rw)
                done_l.append(dn)
                deal_l.append(dl)
                moon_l.append(sm)

            raw_r = jnp.concatenate(rew_l, axis=0)
            dones = jnp.concatenate(done_l, axis=0)
            deals = jnp.concatenate(deal_l, axis=0)
            moons = jnp.concatenate(moon_l, axis=0)

            tr = Transition(
                obs=flat_obs,
                omni=flat_omni,
                action=actions,
                log_prob=log_probs,
                v_used=v_used,
                v_local=v_local,
                v_omni=v_omni,
                reward=raw_r / 26.0,
                done=dones,
                is_pass=is_pass,
            )
            return (tuple(next_st), tuple(next_ob), tuple(next_om), key), (
                tr,
                raw_r,
                deals,
                moons,
                play_ent,
            )

        (group_states, group_obs, group_omni, rng_key), (
            traj,
            raw_rewards,
            deals_done,
            moons_shot,
            rollout_play_ent,
        ) = jax.lax.scan(
            rollout_body,
            (group_states, group_obs, group_omni, rng_key),
            None,
            length=rollout_steps,
        )

        # Adaptive Play Entropy: if mean play entropy < 0.3 nat, double coefficient
        play_mask_f = (~traj.is_pass).astype(jnp.float32)
        mean_play_ent = jnp.sum(rollout_play_ent * play_mask_f) / jnp.maximum(
            jnp.sum(play_mask_f), 1.0
        )
        eff_ent_play = jnp.where(
            mean_play_ent < 0.3, ent_coef_play * 2.0, ent_coef_play
        )

        # 2. GAE (gamma=1.0, lambda=0.95, cut at deal boundary)
        flat_last_obs = jax.tree.map(
            lambda *xs: jnp.concatenate(xs, axis=0), *group_obs
        )
        flat_last_omni = jnp.concatenate(group_omni, axis=0)
        last_feats = extract_features_batch(flat_last_obs)
        last_v, _, _ = forward_critic(
            params["critic"], last_feats.global_feat, flat_last_omni, critic_mode
        )

        def gae_body(carry, tr: Transition):
            gae, next_v = carry
            not_done = 1.0 - tr.done.astype(jnp.float32)
            delta = tr.reward + gamma * next_v * not_done - tr.v_used
            gae = delta + gamma * gae_lambda * not_done * gae
            return (gae, tr.v_used), (gae, gae + tr.v_used)

        _, (advantages, returns) = jax.lax.scan(
            gae_body,
            (jnp.zeros_like(last_v), last_v),
            traj,
            reverse=True,
        )

        flat_traj = jax.tree.map(
            lambda x: x.reshape((batch_size, *x.shape[2:])), traj
        )
        flat_adv = advantages.reshape((batch_size,))
        flat_ret = returns.reshape((batch_size,))

        # 3. PPO Epoch Updates with KL Early Stopping (approx_kl > 0.02)
        def ppo_epoch(carry, _):
            curr_params, curr_opt, key, kl_stopped = carry
            key, perm_key = jax.random.split(key)
            mb_indices = jax.random.permutation(perm_key, batch_size).reshape(
                (num_minibatches, minibatch_size)
            )

            def run_epoch(_):
                def mb_step(inner, idxs):
                    p, opt = inner
                    mb_tr = jax.tree.map(lambda x: x[idxs], flat_traj)
                    mb_adv = flat_adv[idxs]
                    mb_ret = flat_ret[idxs]

                    # Separate Advantage Normalization for Pass vs Play (Slide 17 #4)
                    is_p = mb_tr.is_pass.astype(jnp.float32)
                    is_pl = 1.0 - is_p
                    p_cnt = jnp.maximum(jnp.sum(is_p), 1.0)
                    pl_cnt = jnp.maximum(jnp.sum(is_pl), 1.0)
                    p_mean = jnp.sum(mb_adv * is_p) / p_cnt
                    pl_mean = jnp.sum(mb_adv * is_pl) / pl_cnt
                    p_std = jnp.sqrt(
                        jnp.sum(jnp.square(mb_adv - p_mean) * is_p) / p_cnt + 1e-8
                    )
                    pl_std = jnp.sqrt(
                        jnp.sum(jnp.square(mb_adv - pl_mean) * is_pl) / pl_cnt + 1e-8
                    )
                    norm_adv = jnp.where(
                        mb_tr.is_pass,
                        (mb_adv - p_mean) / p_std,
                        (mb_adv - pl_mean) / pl_std,
                    )

                    # Precompute frozen BC log-probs for KL(pi || pi_BC) anchor
                    mb_feats = extract_features_batch(mb_tr.obs)
                    bc_pass_l, bc_play_l = jax.lax.stop_gradient(
                        forward_actor_from_features(bc_actor_params, mb_feats)
                    )
                    _, bc_pass_lp, _, _ = _masked_dist(
                        bc_pass_l, mb_tr.obs.pass_action_mask
                    )
                    _, bc_play_lp, _, _ = _masked_dist(
                        bc_play_l, mb_tr.obs.play_action_mask
                    )

                    def loss_fn(weights):
                        pass_l, play_l = forward_actor_from_features(
                            weights["actor"], mb_feats
                        )
                        _, vl_pred, vo_pred = forward_critic(
                            weights["critic"],
                            mb_feats.global_feat,
                            mb_tr.omni,
                            critic_mode,
                        )
                        _, pass_lp, pass_probs, pass_ent = _masked_dist(
                            pass_l, mb_tr.obs.pass_action_mask
                        )
                        _, play_lp, play_probs, play_ent = _masked_dist(
                            play_l, mb_tr.obs.play_action_mask
                        )

                        safe_play_a = jnp.clip(mb_tr.action, 0, HAND_SIZE - 1)
                        new_pass_lp = jnp.take_along_axis(
                            pass_lp, mb_tr.action[:, None], axis=-1
                        ).squeeze(-1)
                        new_play_lp = jnp.take_along_axis(
                            play_lp, safe_play_a[:, None], axis=-1
                        ).squeeze(-1)
                        new_lp = jnp.where(mb_tr.is_pass, new_pass_lp, new_play_lp)

                        log_ratio = new_lp - mb_tr.log_prob
                        ratio = jnp.exp(log_ratio)
                        approx_kl = jnp.mean((ratio - 1.0) - log_ratio)

                        surr1 = ratio * norm_adv
                        surr2 = (
                            jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * norm_adv
                        )
                        step_w = jnp.where(mb_tr.is_pass, pass_loss_weight, 1.0)
                        pg_loss = -jnp.mean(step_w * jnp.minimum(surr1, surr2))

                        # Clipped value losses for BOTH local and omniscient critics
                        vl_clip = mb_tr.v_local + jnp.clip(
                            vl_pred - mb_tr.v_local, -clip_eps, clip_eps
                        )
                        vf_local = 0.5 * jnp.mean(
                            jnp.maximum(
                                jnp.square(vl_pred - mb_ret),
                                jnp.square(vl_clip - mb_ret),
                            )
                        )
                        vo_clip = mb_tr.v_omni + jnp.clip(
                            vo_pred - mb_tr.v_omni, -clip_eps, clip_eps
                        )
                        vf_omni = 0.5 * jnp.mean(
                            jnp.maximum(
                                jnp.square(vo_pred - mb_ret),
                                jnp.square(vo_clip - mb_ret),
                            )
                        )
                        vf_loss = vf_local + vf_omni

                        ent_bonus = jnp.mean(
                            jnp.where(
                                mb_tr.is_pass,
                                ent_coef_pass * pass_ent,
                                eff_ent_play * play_ent,
                            )
                        )

                        # KL(pi || pi_BC) regularization (anneals 0.1 -> 0 over 200 iters)
                        kl_pass = jnp.sum(
                            pass_probs
                            * jnp.where(
                                mb_tr.obs.pass_action_mask, pass_lp - bc_pass_lp, 0.0
                            ),
                            axis=-1,
                        )
                        kl_play = jnp.sum(
                            play_probs
                            * jnp.where(
                                mb_tr.obs.play_action_mask, play_lp - bc_play_lp, 0.0
                            ),
                            axis=-1,
                        )
                        kl_bc = jnp.mean(jnp.where(mb_tr.is_pass, kl_pass, kl_play))

                        total = (
                            pg_loss
                            + vf_coef * vf_loss
                            - ent_bonus
                            + kl_bc_coef * kl_bc
                        )
                        return total, (pg_loss, vf_local, vf_omni, approx_kl)

                    (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(p)
                    # Freeze Actor during Critic Warmup!
                    actor_scale = jnp.where(freeze_actor, 0.0, 1.0)
                    grads = {
                        "actor": jax.tree.map(lambda g: g * actor_scale, grads["actor"]),
                        "critic": grads["critic"],
                    }
                    p, opt = adam_update(p, grads, opt, lr=curr_lr)
                    return (p, opt), (loss, *aux)

                (p_out, opt_out), m = jax.lax.scan(
                    mb_step, (curr_params, curr_opt), mb_indices
                )
                ep_kl = jnp.mean(m[4])
                next_stop = (~freeze_actor) & (ep_kl > target_kl)
                return p_out, opt_out, next_stop, tuple(jnp.mean(x) for x in m)

            def skip_epoch(_):
                z = jnp.asarray(0.0, dtype=jnp.float32)
                return curr_params, curr_opt, jnp.asarray(True), (z, z, z, z, z)

            p_out, opt_out, next_stop, ep_metrics = jax.lax.cond(
                kl_stopped, skip_epoch, run_epoch, operand=None
            )
            return (p_out, opt_out, key, next_stop), ep_metrics

        (params, opt_state, rng_key, _), ep_metrics = jax.lax.scan(
            ppo_epoch,
            (params, opt_state, rng_key, jnp.asarray(False)),
            None,
            length=ppo_epochs,
        )

        lo0, hi0 = offsets[0]
        hard_pen = -jnp.sum(raw_rewards[:, lo0:hi0]) / jnp.maximum(
            jnp.sum(deals_done[:, lo0:hi0]), 1
        )
        all_pen = -jnp.sum(raw_rewards) / jnp.maximum(jnp.sum(deals_done), 1)
        total_deals = jnp.maximum(jnp.sum(deals_done), 1)
        moon_rate = jnp.sum(moons_shot) / total_deals

        metrics = (
            hard_pen,
            all_pen,
            jnp.sum(deals_done),
            moon_rate,
            mean_play_ent,
            jnp.mean(ep_metrics[1]),  # pg
            jnp.mean(ep_metrics[2]),  # vf_local
            jnp.mean(ep_metrics[3]),  # vf_omni
            jnp.mean(ep_metrics[4]),  # approx_kl
        )
        return (
            params,
            opt_state,
            group_states,
            group_obs,
            group_omni,
            rng_key,
            metrics,
        )

    return train_iteration


# ---------------------------------------------------------------------------
# 8. Periodic Greedy (argmax) Evaluator & League Evaluation Helpers
# ---------------------------------------------------------------------------


def make_greedy_hard_evaluator(num_envs: int = 128, steps: int = 140):
    """Evaluate greedy (argmax) policy against 3 rule-hard opponents (Slide 17 #5)."""
    reset_fn, step_fn = make_pool_env_ops("rule-hard")

    @jax.jit
    def evaluate(actor_params, key):
        r_keys = jax.random.split(key, num_envs)
        seats = jnp.arange(num_envs, dtype=jnp.int32) % NUM_PLAYERS
        states, obs, _ = jax.vmap(lambda rk, s: reset_fn(rk, s, actor_params))(
            r_keys, seats
        )

        def body(carry, step_i):
            st, ob = carry
            pass_l, play_l = forward_actor(actor_params, ob)
            p_act = jnp.argmax(
                jnp.where(ob.pass_action_mask, pass_l, -1e9), axis=-1
            ).astype(jnp.int32)
            pl_act = jnp.argmax(
                jnp.where(ob.play_action_mask, play_l, -1e9), axis=-1
            ).astype(jnp.int32)
            acts = jnp.where(ob.match.phase == PASS, p_act, pl_act)
            rk = jax.random.split(jax.random.fold_in(key, step_i + 1000), num_envs)
            ns, no, _, rew, _, dl, sm = jax.vmap(
                lambda s, a, k: step_fn(s, a, actor_params, k)
            )(st, acts, rk)
            return (ns, no), (rew, dl, sm)

        _, (rews, deals, moons) = jax.lax.scan(
            body, (states, obs), jnp.arange(steps)
        )
        pen = -jnp.sum(rews) / jnp.maximum(jnp.sum(deals), 1)
        m_rate = jnp.sum(moons) / jnp.maximum(jnp.sum(deals), 1)
        return pen, m_rate, jnp.sum(deals)

    return evaluate


def make_rule_submission(difficulty: str) -> heart.Submission:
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
        description="Train HEART v2: Set-Transformer Actor + BC + Dual Centralized Critic + Multi-Snapshot League PPO."
    )
    parser.add_argument("--bc-steps", type=int, default=40, help="BC warm-start steps")
    parser.add_argument("--bc-lr", type=float, default=1e-3, help="BC learning rate")
    parser.add_argument(
        "--critic-warmup",
        type=int,
        default=20,
        help="Iterations to train Critic with Actor frozen (Slide 15)",
    )
    parser.add_argument(
        "--bc-kl-init",
        type=float,
        default=0.1,
        help="Initial KL(pi || pi_BC) penalty coefficient",
    )
    parser.add_argument(
        "--bc-kl-iters",
        type=int,
        default=200,
        help="Iterations over which KL(pi || pi_BC) anneals to 0",
    )
    parser.add_argument(
        "--critic-mode",
        type=str,
        default="dual",
        choices=("local", "central", "dual"),
        help="Critic architecture: local (private), central (omniscient), or dual (0.5/0.5)",
    )
    parser.add_argument("--iterations", type=int, default=1000, help="Total PPO iterations")
    parser.add_argument("--total-envs", type=int, default=256, help="Total parallel envs (divisible by 8)")
    parser.add_argument("--rollout-steps", type=int, default=56, help="Rollout steps per iter")
    parser.add_argument("--lr-start", type=float, default=3e-4, help="Initial PPO LR (Slide 15)")
    parser.add_argument("--lr-end", type=float, default=1e-4, help="Final PPO LR (Slide 15)")
    parser.add_argument(
        "--snapshot-every",
        type=int,
        default=50,
        help="Push Actor checkpoint to Self-Play ring buffer every N iters (Slide 15)",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=50,
        help="Run greedy (argmax) evaluation vs rule-hard every N iters (Slide 17 #5)",
    )
    parser.add_argument("--hidden-dim", type=int, default=384, help="Global trunk hidden dim")
    parser.add_argument("--trunk-out-dim", type=int, default=256, help="Global trunk output dim")
    parser.add_argument("--slot-dim", type=int, default=64, help="Slot attention embedding dim")
    parser.add_argument("--num-attn-layers", type=int, default=2, help="Number of Self-Attention layers per head")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="submissions/my-v2-agent",
        help="Output directory for entry.bin, entry.toml, validation.json",
    )
    parser.add_argument("--name", type=str, default="slot-attn-v2", help="Submission alias")
    parser.add_argument(
        "--description",
        type=str,
        default="Slot Self-Attention PPO with BC warm-start, Dual Centralized Critic, and Multi-Snapshot League",
        help="Submission description",
    )
    parser.add_argument(
        "--eval-league",
        action="store_true",
        help="Run official league evaluation against rule bots, custom-heuristic, and existing submissions",
    )
    args = parser.parse_args()

    print(
        f"[HEART v2] Devices: {jax.devices()} | Critic: {args.critic_mode} | "
        f"BC: {args.bc_steps} | Warmup: {args.critic_warmup} | Iters: {args.iterations}"
    )
    key = jax.random.key(args.seed)
    key, init_key, reset_key = jax.random.split(key, 3)

    params = init_params(
        init_key,
        hidden_dim=args.hidden_dim,
        trunk_out_dim=args.trunk_out_dim,
        slot_dim=args.slot_dim,
        num_attn_layers=args.num_attn_layers,
    )
    act_cnt = sum(x.size for x in jax.tree.leaves(params["actor"]))
    crt_cnt = sum(x.size for x in jax.tree.leaves(params["critic"]))
    print(
        f"[HEART v2] Actor Params: {act_cnt:,} (exported) | "
        f"Critic Params: {crt_cnt:,} (training-only, 0 FLOPs at eval)"
    )

    # Full League Pool: rule-hard (37.5%), rule-medium (12.5%), rule-easy (12.5%),
    # custom-heuristic (12.5%), multi-snapshot self-play (25%)
    unit = args.total_envs // 8
    group_kinds = (
        "rule-hard",
        "rule-medium",
        "rule-easy",
        "custom-heuristic",
        "self-play",
    )
    group_sizes = (unit * 3, unit, unit, unit, args.total_envs - unit * 6)
    env_groups = tuple(make_pool_env_ops(k) for k in group_kinds)

    opp_actor = jax.tree.map(jnp.array, params["actor"])
    init_st, init_ob, init_om = [], [], []
    for g_idx, ((reset_fn, _), sz) in enumerate(zip(env_groups, group_sizes)):
        r_keys = jax.random.split(jax.random.fold_in(reset_key, g_idx), sz)
        seats = jnp.arange(sz, dtype=jnp.int32) % NUM_PLAYERS
        st, ob, om = jax.vmap(lambda rk, s: reset_fn(rk, s, opp_actor))(r_keys, seats)
        init_st.append(st)
        init_ob.append(ob)
        init_om.append(om)
    group_states = tuple(init_st)
    group_obs = tuple(init_ob)
    group_omni = tuple(init_om)

    start_time = time.perf_counter()

    # --- Stage 1: Behavioral Cloning Warm-Start ---
    if args.bc_steps > 0:
        print(f"\n[Stage 1: Behavioral Cloning] {args.bc_steps} steps...")
        bc_opt = adam_init(params["actor"])
        bc_step = make_bc_step(env_groups, bc_rollout_steps=28, bc_lr=args.bc_lr)
        for s_idx in range(1, args.bc_steps + 1):
            (
                params["actor"],
                bc_opt,
                group_states,
                group_obs,
                group_omni,
                key,
                bc_loss,
                bc_acc,
            ) = bc_step(
                params["actor"], bc_opt, group_states, group_obs, group_omni, key
            )
            if s_idx == 1 or s_idx % 10 == 0 or s_idx == args.bc_steps:
                print(
                    f"  BC {s_idx:3d}/{args.bc_steps} | "
                    f"CE Loss: {float(bc_loss):.4f} | "
                    f"Acc: {float(bc_acc)*100:5.1f}% | "
                    f"Time: {time.perf_counter() - start_time:5.1f}s"
                )

    bc_actor_params = jax.tree.map(jnp.array, params["actor"])
    snapshot_pool: list[dict] = [jax.tree.map(jnp.array, params["actor"])]
    max_snapshots = 6

    # --- Stage 2: Stabilized Dual-Critic PPO + Multi-Snapshot League ---
    print(
        f"\n[Stage 2: League PPO] {args.iterations} iters | "
        f"Groups: {dict(zip(group_kinds, group_sizes))}"
    )
    ppo_opt = adam_init(params)
    ppo_step = make_ppo_step(
        env_groups=env_groups,
        group_sizes=group_sizes,
        rollout_steps=args.rollout_steps,
        critic_mode=args.critic_mode,
        gamma=1.0,
        gae_lambda=0.95,
    )
    greedy_eval = make_greedy_hard_evaluator(num_envs=128, steps=140)

    best_greedy_pen = float("inf")
    best_actor_params = jax.tree.map(jnp.array, params["actor"])

    for it in range(1, args.iterations + 1):
        # Rotate across past checkpoints in the Self-Play ring buffer
        opp_actor = snapshot_pool[(it - 1) % len(snapshot_pool)]

        freeze_actor = jnp.asarray(it <= args.critic_warmup)
        # Cosine LR schedule from lr_start -> lr_end
        progress = min(1.0, max(0.0, (it - args.critic_warmup) / max(1, args.iterations - args.critic_warmup)))
        curr_lr = jnp.asarray(
            args.lr_end
            + 0.5 * (args.lr_start - args.lr_end) * (1.0 + np.cos(np.pi * progress)),
            dtype=jnp.float32,
        )
        # Anneal KL(pi || pi_BC) from bc_kl_init -> 0 over bc_kl_iters (after warmup)
        if args.bc_steps > 0 and args.bc_kl_iters > 0:
            kl_prog = min(
                1.0, max(0.0, (it - args.critic_warmup) / float(args.bc_kl_iters))
            )
            kl_bc_coef = jnp.asarray(
                args.bc_kl_init * (1.0 - kl_prog), dtype=jnp.float32
            )
        else:
            kl_bc_coef = jnp.asarray(0.0, dtype=jnp.float32)

        (
            params,
            ppo_opt,
            group_states,
            group_obs,
            group_omni,
            key,
            metrics,
        ) = ppo_step(
            params,
            ppo_opt,
            bc_actor_params,
            opp_actor,
            group_states,
            group_obs,
            group_omni,
            key,
            curr_lr,
            kl_bc_coef,
            freeze_actor,
        )

        (
            hard_pen,
            all_pen,
            deals_cnt,
            moon_rate,
            play_ent,
            pg_l,
            vf_loc,
            vf_omn,
            kl_val,
        ) = (float(x) for x in metrics)

        # Save snapshot to Self-Play ring buffer every N iters
        if args.snapshot_every > 0 and it > args.critic_warmup and it % args.snapshot_every == 0:
            snapshot_pool.append(jax.tree.map(jnp.array, params["actor"]))
            if len(snapshot_pool) > max_snapshots:
                snapshot_pool.pop(0)

        if it == 1 or it == args.critic_warmup or it % 20 == 0 or it == args.iterations:
            tag = "[WARMUP]" if it <= args.critic_warmup else "        "
            print(
                f"  Iter {it:4d}/{args.iterations} {tag} | "
                f"vsHard: {hard_pen:5.2f} | Pool: {all_pen:5.2f} | "
                f"Ent: {play_ent:4.2f} | KL: {kl_val:.4f} | "
                f"VF(loc/omn): {vf_loc:.3f}/{vf_omn:.3f} | "
                f"Moon: {moon_rate*100:4.2f}% | "
                f"Time: {time.perf_counter() - start_time:6.1f}s"
            )

        # Periodic Greedy (argmax) Evaluation vs rule-hard (Slide 17 #5)
        if args.eval_every > 0 and (it % args.eval_every == 0 or it == args.iterations):
            g_pen, g_moon, g_deals = greedy_eval(params["actor"], jax.random.key(999))
            g_pen_f = float(g_pen)
            marker = ""
            if g_pen_f < best_greedy_pen:
                best_greedy_pen = g_pen_f
                best_actor_params = jax.tree.map(jnp.array, params["actor"])
                marker = " *BEST*"
            print(
                f"    --> [Greedy argmax Eval @ {it}] vsHard: {g_pen_f:5.3f} "
                f"(Moon: {float(g_moon)*100:4.2f}%, Deals: {int(g_deals)}){marker}"
            )

    # --- Stage 3: Export Actor Only & Official League Evaluation ---
    out_path = Path(args.output_dir)
    entry = heart.save_submission(
        make_exportable_policy(best_actor_params),
        out_path,
        name=args.name,
        description=args.description,
    )
    print(
        f"\n[Export Success] Saved to {out_path}:\n"
        f"  - Size:  {entry.size_bytes:,} bytes (limit: 8,388,608 bytes)\n"
        f"  - FLOPs: {entry.flops_per_decision:,.0f} flops/decision (limit: 5,000,000)\n"
        f"  - Best Greedy vsHard Penalty/Deal: {best_greedy_pen:.3f}"
    )

    if args.eval_league:
        print("\n[Stage 3: Official League Evaluation]")
        entries = [
            entry,
            make_rule_submission("hard"),
            make_rule_submission("medium"),
            make_rule_submission("easy"),
            make_custom_heuristic_submission(),
        ]
        # Include any existing submissions (calmdown-zye, my-ppo-sp-agent, etc.)
        for sub_name in ("hyunwoo-jung", "calmdown-zye", "my-v2-agent", "my-ppo-sp-agent"):
            sub_bin = Path("submissions") / sub_name / "entry.bin"
            if sub_bin.exists() and sub_bin.parent.resolve() != out_path.resolve():
                entries.append(heart.load_submission(sub_bin.read_bytes(), sub_name))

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
