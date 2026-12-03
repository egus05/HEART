"""HEART (classic-v0) v3 Flagship Trainer:
Trick-History Multi-Scale Retention (RetNet) + SwiGLU 2-Layer Play Set Transformer
+ Lean 1-Layer Pass Transformer + Dual Centralized Critic + Strong RL League Pool.

Key v3 Upgrades over v2:
  1. Trick-History Multi-Scale Retention (RetNet):
     Encodes the temporal sequence of the 13 tricks (13 x 30 seat-canonicalized
     trick tokens) with 4-Head Causal Multi-Scale Decay (gamma = 0.50, 0.72, 0.88, 0.98)
     + GroupNorm + Swish Gating, capturing opponent intent & moon-shot buildup over time.
  2. Budget-Optimal FLOPs Allocation (~4.5M - 4.8M FLOPs, < 5M limit):
     - Trims Pass Head to a lean 1-Layer Attention (slot_dim=48) since passing happens
       only 1/14th of decisions.
     - Reinvests the saved FLOPs + remaining budget into Trick-History Retention and
       a high-capacity 2-Layer Play Set Transformer (slot_dim=80) with SwiGLU FFN.
  3. Strong RL League Opponent Pool (75% Strong RL + 25% Rule Anchors):
     Spars directly against `hyunwoo-jung` (25%), `calmdown-zye` (12.5%),
     Multi-Snapshot Self-Play (37.5%), `rule-hard` (12.5%), and `custom-heuristic` (12.5%).
  4. League-Aligned Greedy (`argmax`) Checkpoint Selection:
     Evaluates greedy `argmax` against a strong mixed table (`hyunwoo-jung` +
     `calmdown-zye` + `rule-hard`) so the saved checkpoint optimizes true league rank,
     not rule-bot overfitting.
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
from train_v2 import (
    AdamState,
    PoolEnvState,
    _all_seat_slots,
    _extract_omni_single,
    _init_linear,
    _init_ln,
    _layer_norm,
    _linear,
    _seat_obs,
    _sync_all_hands,
    adam_init,
    adam_update,
    custom_heuristic_pass,
    custom_heuristic_play,
    make_custom_heuristic_submission,
    make_rule_submission,
)


# ---------------------------------------------------------------------------
# 1. Feature Extraction (Global 378 + Trick History 13x30 + Slots 13x18 + Pass 286x4)
# ---------------------------------------------------------------------------


class ExtractedFeaturesV3(NamedTuple):
    global_feat: jax.Array  # [B, 378]
    trick_seq: jax.Array  # [B, 13, 30] temporal trick sequence for Multi-Scale Retention
    trick_valid: jax.Array  # [B, 13] bool (completed tricks)
    trick_index: jax.Array  # [B] int32 (0..13)
    play_slot_feat: jax.Array  # [B, 13, 18]
    pass_slot_feat: jax.Array  # [B, 13, 18]
    pass_combo_feat: jax.Array  # [B, 286, 4]
    play_slot_valid: jax.Array  # [B, 13] bool


def _extract_single_v3(obs: ClassicSingleAgentObservation) -> ExtractedFeaturesV3:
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
    safe_passed = jnp.clip(passed_ids.astype(jnp.int32), 0, NUM_CARDS - 1)
    passed_mask = (
        jnp.zeros((NUM_CARDS,), dtype=jnp.float32)
        .at[safe_passed]
        .max((passed_ids >= 0).astype(jnp.float32))
    )
    rcvd_ids = obs.match.cards_received
    safe_rcvd = jnp.clip(rcvd_ids.astype(jnp.int32), 0, NUM_CARDS - 1)
    rcvd_mask = (
        jnp.zeros((NUM_CARDS,), dtype=jnp.float32)
        .at[safe_rcvd]
        .max((rcvd_ids >= 0).astype(jnp.float32))
    )
    still_out_passed = passed_mask * unseen

    # Recover trick leaders for all 13 tricks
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
    trick_leaders = jnp.concatenate([t0_leader[None], prev_winners], axis=0)  # (13,)

    pos_offsets = jnp.arange(NUM_PLAYERS, dtype=jnp.int32)[None, :]
    hist_seats = (trick_leaders[:, None] + pos_offsets) % NUM_PLAYERS  # (13, 4)
    hist_cards = game.trick_history  # (13, 4)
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

    # --- Temporal Trick Sequence (13 x 30) for Multi-Scale Retention ---
    trick_done = jnp.arange(13, dtype=jnp.int32) < game.trick_index  # (13,)
    # Map each trick's 4 cards from play order -> relative seat order [me, left, across, right]
    # In trick t, seat s played at play_pos = (s - trick_leaders[t]) % 4
    rel_pos_in_trick = (rel_seats[None, :] - trick_leaders[:, None]) % NUM_PLAYERS  # (13, 4)
    trick_cards_by_rel = jnp.take_along_axis(safe_hist_cards, rel_pos_in_trick, axis=1)  # (13, 4)
    t_suits_oh = jax.nn.one_hot(CARD_SUITS[trick_cards_by_rel], NUM_SUITS)  # (13, 4, 4)
    t_ranks = (CARD_RANKS[trick_cards_by_rel].astype(jnp.float32) / 12.0)[:, :, None]  # (13, 4, 1)
    t_is_pt = POINT_CARD_MASK[trick_cards_by_rel].astype(jnp.float32)[:, :, None]  # (13, 4, 1)
    per_seat_card_feat = jnp.concatenate([t_suits_oh, t_ranks, t_is_pt], axis=-1).reshape(
        (13, 24)
    )

    rel_winner_idx = (game.trick_winners.astype(jnp.int32) - me) % NUM_PLAYERS
    t_winner_oh = jax.nn.one_hot(rel_winner_idx, NUM_PLAYERS)  # (13, 4)
    t_points = (
        jnp.sum(
            HEART_MASK[safe_hist_cards].astype(jnp.float32)
            + 13.0 * (safe_hist_cards == QUEEN_OF_SPADES).astype(jnp.float32),
            axis=1,
            keepdims=True,
        )
        / 26.0
    )  # (13, 1)
    t_done_f = trick_done.astype(jnp.float32)[:, None]  # (13, 1)
    trick_seq = jnp.concatenate(
        [per_seat_card_feat * t_done_f, t_winner_oh * t_done_f, t_points * t_done_f, t_done_f],
        axis=-1,
    )  # (13, 30)

    # --- Global Context (378 dims) ---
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
    )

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

    return ExtractedFeaturesV3(
        global_feat=global_feat,
        trick_seq=trick_seq,
        trick_valid=trick_done,
        trick_index=game.trick_index.astype(jnp.int32),
        play_slot_feat=play_slot_feat,
        pass_slot_feat=pass_slot_feat,
        pass_combo_feat=pass_combo_feat,
        play_slot_valid=(obs.play_hand_cards >= 0),
    )


extract_features_v3_batch = jax.vmap(_extract_single_v3)


# ---------------------------------------------------------------------------
# 2. Multi-Scale Retention (RetNet) + SwiGLU Set Transformer Architecture
# ---------------------------------------------------------------------------


def _init_swiglu_attn_block(key, dim: int, ffn_dim: int) -> dict:
    ks = jax.random.split(key, 6)
    return {
        "ln1": _init_ln(dim),
        "qkv": _init_linear(ks[0], dim, dim * 3, scale=1.0),
        "proj": _init_linear(ks[1], dim, dim, scale=0.5),
        "ln2": _init_ln(dim),
        "gate_up": _init_linear(ks[2], dim, ffn_dim * 2, scale=jnp.sqrt(2.0)),
        "down": _init_linear(ks[3], ffn_dim, dim, scale=0.5),
    }


def _init_retention_block(key, in_dim: int, ret_dim: int) -> dict:
    ks = jax.random.split(key, 6)
    return {
        "in_proj": _init_linear(ks[0], in_dim, ret_dim, scale=jnp.sqrt(2.0)),
        "ln": _init_ln(ret_dim),
        "qkvg": _init_linear(ks[1], ret_dim, ret_dim * 4, scale=1.0),
        "gn_g": jnp.ones((4, ret_dim // 4), dtype=jnp.float32),
        "gn_b": jnp.zeros((4, ret_dim // 4), dtype=jnp.float32),
        "out_proj": _init_linear(ks[2], ret_dim, ret_dim, scale=0.5),
    }


def init_params_v3(
    key: jax.Array,
    hidden_dim: int = 384,
    trunk_out_dim: int = 256,
    ret_dim: int = 48,
    play_slot_dim: int = 72,
    pass_slot_dim: int = 48,
) -> dict:
    k_act, k_crt = jax.random.split(key)
    ka = jax.random.split(k_act, 16)
    kc = jax.random.split(k_crt, 8)

    d_global = 378
    d_trick = 30
    d_omni = 312
    d_slot = 18
    d_combo = 4

    actor = {
        # 1. Trick-History Multi-Scale Retention (13 x 30 -> 48 temporal summary)
        "trick_ret": _init_retention_block(ka[0], d_trick, ret_dim),
        # 2. Global Trunk (378 + 48 = 426 -> 384 -> 256)
        "g_fc1": _init_linear(ka[1], d_global + ret_dim, hidden_dim, scale=jnp.sqrt(2.0)),
        "g_ln1": _init_ln(hidden_dim),
        "g_fc2": _init_linear(ka[2], hidden_dim, trunk_out_dim, scale=jnp.sqrt(2.0)),
        "g_ln2": _init_ln(trunk_out_dim),
        # 3. High-Capacity 2-Layer Play Set Transformer with SwiGLU (slot_dim=80)
        "play_ctx": _init_linear(ka[3], trunk_out_dim, play_slot_dim, scale=jnp.sqrt(2.0)),
        "play_slot_in": _init_linear(ka[4], d_slot, play_slot_dim, scale=jnp.sqrt(2.0)),
        "play_attn_0": _init_swiglu_attn_block(ka[5], play_slot_dim, play_slot_dim * 2),
        "play_attn_1": _init_swiglu_attn_block(ka[6], play_slot_dim, play_slot_dim * 2),
        "play_out1": _init_linear(ka[7], play_slot_dim * 2, play_slot_dim, scale=jnp.sqrt(2.0)),
        "play_out2": _init_linear(ka[8], play_slot_dim, 1, scale=0.01),
        # 4. Lean 1-Layer Pass Set Transformer (slot_dim=48 -> 286 combos)
        "pass_ctx": _init_linear(ka[9], trunk_out_dim, pass_slot_dim, scale=jnp.sqrt(2.0)),
        "pass_slot_in": _init_linear(ka[10], d_slot, pass_slot_dim, scale=jnp.sqrt(2.0)),
        "pass_attn_0": _init_swiglu_attn_block(ka[11], pass_slot_dim, pass_slot_dim * 2),
        "pass_slot_emb": _init_linear(ka[12], pass_slot_dim, 24, scale=jnp.sqrt(2.0)),
        "pass_slot_score": _init_linear(ka[13], 24, 1, scale=0.05),
        "pass_combo_w": _init_linear(ka[14], 24 + d_combo, 1, scale=0.05),
    }

    # Training-Only Dual Critic (0 FLOPs at inference!)
    critic = {
        "vl_fc1": _init_linear(kc[0], d_global + ret_dim, 512, scale=jnp.sqrt(2.0)),
        "vl_fc2": _init_linear(kc[1], 512, 256, scale=jnp.sqrt(2.0)),
        "vl_out": _init_linear(kc[2], 256, 1, scale=0.1),
        "vo_fc1": _init_linear(kc[3], d_global + ret_dim + d_omni, 512, scale=jnp.sqrt(2.0)),
        "vo_fc2": _init_linear(kc[4], 512, 256, scale=jnp.sqrt(2.0)),
        "vo_out": _init_linear(kc[5], 256, 1, scale=0.1),
    }
    return {"actor": actor, "critic": critic}


# Precomputed 4-head causal Multi-Scale Retention decay matrix D: [4, 13, 13]
_T_IDX = jnp.arange(13, dtype=jnp.float32)
_DIFF = _T_IDX[:, None] - _T_IDX[None, :]  # (13, 13)
_CAUSAL = _DIFF >= 0
_GAMMAS = jnp.array([0.50, 0.72, 0.88, 0.98], dtype=jnp.float32)[:, None, None]
_RET_DECAY = jnp.where(_CAUSAL[None, :, :], jnp.power(_GAMMAS, jnp.maximum(_DIFF[None, :, :], 0.0)), 0.0)


def _trick_retention(
    trick_seq: jax.Array,
    trick_valid: jax.Array,
    trick_index: jax.Array,
    blk: dict,
) -> jax.Array:
    """Multi-Scale Retention (RetNet) over the 13-trick temporal history.

    Returns a [B, ret_dim] summary of the latest completed trick state.
    """
    bsz, seq_len, _ = trick_seq.shape
    num_heads = 4
    x = jax.nn.silu(_linear(trick_seq, blk["in_proj"]))  # [B, 13, R]
    ret_dim = x.shape[-1]
    head_dim = ret_dim // num_heads

    h = _layer_norm(x, blk["ln"])
    qkvg = _linear(h, blk["qkvg"]).reshape((bsz, seq_len, 4, num_heads, head_dim))
    q, k, v, g = qkvg[:, :, 0], qkvg[:, :, 1], qkvg[:, :, 2], qkvg[:, :, 3]

    # (Q K^T / sqrt(d)) * D_causal * valid_key_mask
    scores = jnp.einsum("bshd,bthd->bhst", q, k) / jnp.sqrt(float(head_dim))
    decay = _RET_DECAY[None, :, :, :] * trick_valid[:, None, None, :].astype(jnp.float32)
    ret_out = jnp.einsum("bhst,bthd->bshd", scores * decay, v)  # [B, 13, 4, Dh]

    # GroupNorm per head (standard RetNet)
    mean = jnp.mean(ret_out, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(ret_out - mean), axis=-1, keepdims=True)
    gn = (ret_out - mean) * jax.lax.rsqrt(var + 1e-5) * blk["gn_g"][None, None, :, :] + blk["gn_b"][None, None, :, :]

    # Swish gating + output projection + residual
    gated = (gn * jax.nn.silu(g)).reshape((bsz, seq_len, ret_dim))
    seq_out = x + _linear(gated, blk["out_proj"])  # [B, 13, R]

    # Select latest completed trick (trick_index - 1); zero out before trick 1 completes
    last_idx = jnp.clip(trick_index - 1, 0, seq_len - 1)
    summary = jnp.take_along_axis(seq_out, last_idx[:, None, None], axis=1)[:, 0, :]
    return jnp.where((trick_index > 0)[:, None], summary, 0.0)


def _swiglu_attn_block(
    x: jax.Array, valid_mask: jax.Array, blk: dict, num_heads: int = 4
) -> jax.Array:
    """Pre-LN Multi-Head Self-Attention + SwiGLU FFN over 13 card slots."""
    bsz, seq_len, dim = x.shape
    head_dim = dim // num_heads

    h = _layer_norm(x, blk["ln1"])
    qkv = _linear(h, blk["qkv"]).reshape((bsz, seq_len, 3, num_heads, head_dim))
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

    scores = jnp.einsum("bshd,bthd->bhst", q, k) / jnp.sqrt(float(head_dim))
    eye = jnp.eye(seq_len, dtype=jnp.bool_)[None, None, :, :]
    scores = jnp.where(valid_mask[:, None, None, :] | eye, scores, -1e9)
    attn = jax.nn.softmax(scores, axis=-1)
    out = jnp.einsum("bhst,bthd->bshd", attn, v).reshape((bsz, seq_len, dim))
    x = x + _linear(out, blk["proj"])

    # SwiGLU FFN: down(silu(gate) * up)
    h2 = _layer_norm(x, blk["ln2"])
    gu = _linear(h2, blk["gate_up"])
    gate, up = jnp.split(gu, 2, axis=-1)
    return x + _linear(jax.nn.silu(gate) * up, blk["down"])


def forward_actor_v3_from_features(
    actor_params: dict, feats: ExtractedFeaturesV3
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return (pass_logits[B, 286], play_logits[B, 13], ret_summary[B, 48])."""
    ret_summary = _trick_retention(
        feats.trick_seq, feats.trick_valid, feats.trick_index, actor_params["trick_ret"]
    )
    g_in = jnp.concatenate([feats.global_feat, ret_summary], axis=-1)  # [B, 426]
    g = jax.nn.silu(_layer_norm(_linear(g_in, actor_params["g_fc1"]), actor_params["g_ln1"]))
    g = jax.nn.silu(_layer_norm(_linear(g, actor_params["g_fc2"]), actor_params["g_ln2"]))

    # High-Capacity 2-Layer Play Set Transformer (SwiGLU, slot_dim=80)
    play_ctx = _linear(g, actor_params["play_ctx"])[:, None, :]
    play_s = jax.nn.silu(_linear(feats.play_slot_feat, actor_params["play_slot_in"]) + play_ctx)
    play_s = _swiglu_attn_block(play_s, feats.play_slot_valid, actor_params["play_attn_0"], num_heads=4)
    play_s = _swiglu_attn_block(play_s, feats.play_slot_valid, actor_params["play_attn_1"], num_heads=4)

    valid_f = feats.play_slot_valid.astype(jnp.float32)[:, :, None]
    hand_summary = jnp.sum(play_s * valid_f, axis=1, keepdims=True) / jnp.maximum(
        jnp.sum(valid_f, axis=1, keepdims=True), 1.0
    )
    play_cat = jnp.concatenate([play_s, jnp.broadcast_to(hand_summary, play_s.shape)], axis=-1)
    play_h = jax.nn.silu(_linear(play_cat, actor_params["play_out1"]))
    play_logits = _linear(play_h, actor_params["play_out2"]).squeeze(-1)

    # Lean 1-Layer Pass Set Transformer (slot_dim=48 -> 286 combos)
    pass_ctx = _linear(g, actor_params["pass_ctx"])[:, None, :]
    pass_s = jax.nn.silu(_linear(feats.pass_slot_feat, actor_params["pass_slot_in"]) + pass_ctx)
    all_valid = jnp.ones_like(feats.play_slot_valid)
    pass_s = _swiglu_attn_block(pass_s, all_valid, actor_params["pass_attn_0"], num_heads=4)
    pass_emb = jax.nn.silu(_linear(pass_s, actor_params["pass_slot_emb"]))
    slot_danger = _linear(pass_emb, actor_params["pass_slot_score"]).squeeze(-1)

    combos = PASS_COMBINATIONS.astype(jnp.int32)
    base_triple = jnp.sum(slot_danger[:, combos], axis=-1)
    triple_emb_sum = jnp.sum(pass_emb[:, combos, :], axis=2)
    combo_in = jnp.concatenate([jax.nn.tanh(triple_emb_sum), feats.pass_combo_feat], axis=-1)
    combo_bonus = _linear(combo_in, actor_params["pass_combo_w"]).squeeze(-1)
    pass_logits = base_triple + combo_bonus

    return pass_logits, play_logits, ret_summary


def forward_actor_v3(actor_params: dict, obs: ClassicSingleAgentObservation):
    p_l, pl_l, _ = forward_actor_v3_from_features(actor_params, extract_features_v3_batch(obs))
    return p_l, pl_l


def forward_actor_v3_single(actor_params: dict, obs: ClassicSingleAgentObservation):
    feats = jax.tree.map(lambda x: x[None, ...], _extract_single_v3(obs))
    p_l, pl_l, _ = forward_actor_v3_from_features(actor_params, feats)
    return p_l[0], pl_l[0]


def forward_critic_v3(
    critic_params: dict,
    global_feat: jax.Array,
    ret_summary: jax.Array,
    omni_feat: jax.Array,
    critic_mode: str = "dual",
):
    g_in = jnp.concatenate([global_feat, jax.lax.stop_gradient(ret_summary)], axis=-1)
    hl = jax.nn.silu(_linear(g_in, critic_params["vl_fc1"]))
    hl = jax.nn.silu(_linear(hl, critic_params["vl_fc2"]))
    v_local = _linear(hl, critic_params["vl_out"]).squeeze(-1)

    omni_in = jnp.concatenate([g_in, omni_feat], axis=-1)
    ho = jax.nn.silu(_linear(omni_in, critic_params["vo_fc1"]))
    ho = jax.nn.silu(_linear(ho, critic_params["vo_fc2"]))
    v_omni = _linear(ho, critic_params["vo_out"]).squeeze(-1)

    if critic_mode == "local":
        v_used = v_local
    elif critic_mode == "central":
        v_used = v_omni
    else:
        v_used = 0.5 * v_local + 0.5 * v_omni
    return v_used, v_local, v_omni


def make_exportable_policy_v3(actor_params: dict):
    def policy(observation: ClassicSingleAgentObservation):
        pass_logits, play_logits = forward_actor_v3(actor_params, observation)
        return pass_logits.astype(jnp.float32), play_logits.astype(jnp.float32)

    return policy


# ---------------------------------------------------------------------------
# 3. Strong RL League Environment Pool (Supports External Exported Submissions!)
# ---------------------------------------------------------------------------


def _where_batch(mask: jax.Array, new_tree, old_tree):
    """Select `new_tree` where `mask[i]` is True, else `old_tree` (batched PyTree)."""
    return jax.tree.map(
        lambda n, o: jnp.where(mask.reshape((-1,) + (1,) * (n.ndim - 1)), n, o),
        new_tree,
        old_tree,
    )


def make_batched_pool_ops_v3(opp_kind: str, external_sub: heart.Submission | None = None):
    """Return natively batched `(reset_batch, step_batch)` for any opponent kind.

    For `opp_kind == 'external'`, calls `external_sub.call` directly on the full
    batch `[B, ...]` (since `jax.export` `call_exported` does not support `vmap`).
    """
    core = ClassicEnv()

    if opp_kind == "external":
        assert external_sub is not None
        step_core_batch = jax.vmap(core.step)
        reset_core_batch = jax.vmap(core.reset)
        slots_batch = jax.vmap(_all_seat_slots)
        seat_obs_batch = jax.vmap(_seat_obs)
        sync_hands_batch = jax.vmap(_sync_all_hands)
        omni_batch = jax.vmap(_extract_omni_single)

        def _advance_batch(
            match, pass_hands, play_hands, learner_seat, opp_key,
            total_reward, deal_completed, shot_moon_by_me,
        ):
            def cond(carry):
                m = carry[0]
                return jnp.any((~m.terminated) & (m.active_player != learner_seat))

            def body(carry):
                m, ph, plh, k, rew, dc, sm = carry
                need = (~m.terminated) & (m.active_player != learner_seat)
                active = m.active_player.astype(jnp.int32)
                s_obs = seat_obs_batch(m, active, ph, plh)
                pass_l, play_l = external_sub.call(s_obs)
                p_act = jnp.argmax(
                    jnp.where(s_obs.pass_action_mask, pass_l, -jnp.inf), axis=-1
                ).astype(jnp.int32)
                slot_act = jnp.argmax(
                    jnp.where(s_obs.play_action_mask, play_l, -jnp.inf), axis=-1
                ).astype(jnp.int32)
                card_act = jnp.take_along_axis(
                    s_obs.play_hand_cards, slot_act[:, None], axis=1
                )[:, 0].astype(jnp.int32)
                acts = jnp.where(m.phase == PASS, p_act, card_act)

                nm, _, step_r, _, info = step_core_batch(m, acts)
                nph, nplh = sync_hands_batch(m, nm, ph, plh)

                seat_r = jnp.take_along_axis(step_r, learner_seat[:, None], axis=1)[:, 0]
                my_moon = info.deal_completed & (info.moon_shooter == learner_seat)

                m_out = _where_batch(need, nm, m)
                ph_out = _where_batch(need, nph, ph)
                plh_out = _where_batch(need, nplh, plh)
                rew_out = jnp.where(need, rew + seat_r, rew)
                dc_out = jnp.where(need, dc | info.deal_completed, dc)
                sm_out = jnp.where(need, sm | my_moon, sm)
                return (m_out, ph_out, plh_out, k, rew_out, dc_out, sm_out)

            return jax.lax.while_loop(
                cond,
                body,
                (match, pass_hands, play_hands, opp_key, total_reward, deal_completed, shot_moon_by_me),
            )

        def reset_batch(keys: jax.Array, learner_seats: jax.Array, opp_actor_params: dict):
            bsz = learner_seats.shape[0]
            split_k = jax.vmap(jax.random.split)(keys)
            m_keys, o_keys = split_k[:, 0], split_k[:, 1]
            match, _ = reset_core_batch(m_keys)
            hands = slots_batch(match)
            zeros_f = jnp.zeros((bsz,), dtype=jnp.float32)
            zeros_b = jnp.zeros((bsz,), dtype=jnp.bool_)
            match, ph, plh, o_keys, _, _, _ = _advance_batch(
                match, hands, hands, learner_seats, o_keys, zeros_f, zeros_b, zeros_b
            )
            return (
                PoolEnvState(match, ph, plh, o_keys, learner_seats),
                seat_obs_batch(match, learner_seats, ph, plh),
                omni_batch(match, learner_seats),
            )

        def step_batch(
            states: PoolEnvState,
            actions: jax.Array,
            opp_actor_params: dict,
            reset_keys: jax.Array,
        ):
            seats = states.learner_seat
            pl_hands = jnp.take_along_axis(states.play_hands, seats[:, None, None], axis=1)[:, 0]
            safe_slots = jnp.clip(actions, 0, HAND_SIZE - 1)
            card_acts = jnp.take_along_axis(pl_hands, safe_slots[:, None], axis=1)[:, 0].astype(jnp.int32)
            core_acts = jnp.where(states.match.phase == PASS, actions, card_acts)

            nm, _, step_r, _, info = step_core_batch(states.match, core_acts)
            nph, nplh = sync_hands_batch(states.match, nm, states.pass_hands, states.play_hands)
            seat_r0 = jnp.take_along_axis(step_r, seats[:, None], axis=1)[:, 0]
            my_moon0 = info.deal_completed & (info.moon_shooter == seats)

            nm, nph, nplh, nkeys, total_r, deal_done, shot_moon = _advance_batch(
                nm, nph, nplh, seats, states.opp_key, seat_r0, info.deal_completed, my_moon0
            )
            terminated = nm.terminated
            next_states = PoolEnvState(nm, nph, nplh, nkeys, seats)
            next_obs = seat_obs_batch(nm, seats, nph, nplh)
            next_omni = omni_batch(nm, seats)

            fresh_st, fresh_ob, fresh_om = reset_batch(reset_keys, seats, opp_actor_params)
            return (
                _where_batch(terminated, fresh_st, next_states),
                _where_batch(terminated, fresh_ob, next_obs),
                _where_batch(terminated, fresh_om, next_omni),
                total_r,
                deal_done | terminated,
                deal_done,
                shot_moon,
            )

        return reset_batch, step_batch

    # Non-external kinds (`rule-*`, `custom-heuristic`, `self-play`): use vmap
    rule_pass = make_rule_pass_policy(opp_kind.split("-")[1]) if opp_kind.startswith("rule-") else None
    rule_play = make_rule_policy(opp_kind.split("-")[1]) if opp_kind.startswith("rule-") else None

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
        s_obs = _seat_obs(match, seat, pass_hands, play_hands)
        pass_l, play_l = forward_actor_v3_single(opp_actor_params, s_obs)
        pass_masked = jnp.where(s_obs.pass_action_mask, pass_l * 3.0, -1e9)
        play_masked = jnp.where(s_obs.play_action_mask, play_l * 3.0, -1e9)
        p_act = jax.random.categorical(key, pass_masked).astype(jnp.int32)
        slot_act = jax.random.categorical(key, play_masked).astype(jnp.int32)
        card_act = s_obs.play_hand_cards[slot_act].astype(jnp.int32)
        return jnp.where(match.phase == PASS, p_act, card_act)

    def _advance(
        match, pass_hands, play_hands, learner_seat, opp_key, opp_actor_params,
        total_reward, deal_completed, shot_moon_by_me,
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
            return (nm, nph, nplh, k, rew + step_r[learner_seat], dc | info.deal_completed, sm | my_moon)

        return jax.lax.while_loop(
            cond, body,
            (match, pass_hands, play_hands, opp_key, total_reward, deal_completed, shot_moon_by_me),
        )

    def reset_single(key: jax.Array, learner_seat: jax.Array, opp_actor_params: dict):
        m_key, o_key = jax.random.split(key)
        match, _ = core.reset(m_key)
        hands = _all_seat_slots(match)
        match, ph, plh, o_key, _, _, _ = _advance(
            match, hands, hands, learner_seat, o_key, opp_actor_params,
            jnp.asarray(0.0, dtype=jnp.float32), jnp.asarray(False), jnp.asarray(False),
        )
        return (
            PoolEnvState(match, ph, plh, o_key, learner_seat),
            _seat_obs(match, learner_seat, ph, plh),
            _extract_omni_single(match, learner_seat),
        )

    def step_single(state: PoolEnvState, action: jax.Array, opp_actor_params: dict, reset_key: jax.Array):
        seat = state.learner_seat
        pl_hand = state.play_hands[seat]
        safe_slot = jnp.clip(action, 0, HAND_SIZE - 1)
        core_action = jnp.where(state.match.phase == PASS, action, pl_hand[safe_slot].astype(jnp.int32))
        nm, _, step_r, _, info = core.step(state.match, core_action)
        nph, nplh = _sync_all_hands(state.match, nm, state.pass_hands, state.play_hands)
        my_moon0 = info.deal_completed & (info.moon_shooter == seat)
        nm, nph, nplh, nkey, total_r, deal_done, shot_moon = _advance(
            nm, nph, nplh, seat, state.opp_key, opp_actor_params,
            step_r[seat], info.deal_completed, my_moon0,
        )
        terminated = nm.terminated
        next_state = PoolEnvState(nm, nph, nplh, nkey, seat)
        next_obs = _seat_obs(nm, seat, nph, nplh)
        next_omni = _extract_omni_single(nm, seat)

        fresh_state, fresh_obs, fresh_omni = reset_single(reset_key, seat, opp_actor_params)
        return (
            jax.tree.map(lambda f, n: jnp.where(terminated, f, n), fresh_state, next_state),
            jax.tree.map(lambda f, n: jnp.where(terminated, f, n), fresh_obs, next_obs),
            jnp.where(terminated, fresh_omni, next_omni),
            total_r,
            deal_done | terminated,
            deal_done,
            shot_moon,
        )

    def reset_batch(keys, seats, opp_actor_params):
        return jax.vmap(lambda rk, s: reset_single(rk, s, opp_actor_params))(keys, seats)

    def step_batch(states, actions, opp_actor_params, reset_keys):
        return jax.vmap(lambda s, a, rk: step_single(s, a, opp_actor_params, rk))(
            states, actions, reset_keys
        )

    return reset_batch, step_batch


# ---------------------------------------------------------------------------
# 4. Stage 1: BC Warm-Start (v3)
# ---------------------------------------------------------------------------


def make_bc_step_v3(env_groups: tuple, bc_rollout_steps: int = 28, bc_lr: float = 1e-3):
    hard_pass = make_rule_pass_policy("hard")
    hard_play = make_rule_policy("hard")

    def _teacher_action(obs: ClassicSingleAgentObservation, key: jax.Array, use_custom: bool):
        if use_custom:
            p_act = custom_heuristic_pass(obs.match, key)
            c_act = custom_heuristic_play(obs.match, key)
        else:
            p_act = hard_pass(obs.match, key)
            c_act = hard_play(obs.match.game, key)
        slot_act = jnp.argmax(obs.play_hand_cards == c_act).astype(jnp.int32)
        return jnp.where(obs.match.phase == PASS, p_act, slot_act)

    @jax.jit
    def bc_iteration(actor_params, opt_state, group_states, group_obs, group_omni, rng_key):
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
                t_acts = jax.vmap(lambda o, k: _teacher_action(o, k, use_custom))(ob, t_keys)
                ns, no, nom, _, _, _, _ = step_fn(st, t_acts, actor_params, r_keys)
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

        (group_states, group_obs, group_omni, rng_key), (all_obs, all_act, all_pass) = jax.lax.scan(
            collect_body, (group_states, group_obs, group_omni, rng_key), None, length=bc_rollout_steps
        )
        total_samples = all_act.size
        flat_obs = jax.tree.map(lambda x: x.reshape((total_samples, *x.shape[2:])), all_obs)
        flat_act = all_act.reshape((total_samples,))
        flat_pass = all_pass.reshape((total_samples,))

        num_mb = 8
        mb_size = total_samples // num_mb

        def bc_epoch(carry, _):
            p, opt, key = carry
            key, perm_k = jax.random.split(key)
            mb_idxs = jax.random.permutation(perm_k, total_samples).reshape((num_mb, mb_size))

            def mb_step(inner, idxs):
                w, o_st = inner
                mb_o = jax.tree.map(lambda x: x[idxs], flat_obs)
                mb_a = flat_act[idxs]
                mb_p = flat_pass[idxs]

                def ce_loss(weights):
                    pass_l, play_l = forward_actor_v3(weights, mb_o)
                    pass_lp = jax.nn.log_softmax(jnp.where(mb_o.pass_action_mask, pass_l, -1e9), axis=-1)
                    play_lp = jax.nn.log_softmax(jnp.where(mb_o.play_action_mask, play_l, -1e9), axis=-1)
                    safe_play_a = jnp.clip(mb_a, 0, HAND_SIZE - 1)
                    nll_pass = -jnp.take_along_axis(pass_lp, mb_a[:, None], axis=-1).squeeze(-1)
                    nll_play = -jnp.take_along_axis(play_lp, safe_play_a[:, None], axis=-1).squeeze(-1)
                    loss = jnp.mean(jnp.where(mb_p, nll_pass, nll_play))

                    pred_pass = jnp.argmax(jnp.where(mb_o.pass_action_mask, pass_l, -1e9), axis=-1)
                    pred_play = jnp.argmax(jnp.where(mb_o.play_action_mask, play_l, -1e9), axis=-1)
                    acc = jnp.mean(jnp.where(mb_p, pred_pass == mb_a, pred_play == safe_play_a))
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
            actor_params, opt_state, group_states, group_obs, group_omni,
            rng_key, jnp.mean(losses), jnp.mean(accs),
        )

    return bc_iteration


# ---------------------------------------------------------------------------
# 5. Stage 2: Stabilized Dual-Critic League PPO (v3)
# ---------------------------------------------------------------------------


class TransitionV3(NamedTuple):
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


def make_ppo_step_v3(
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
        params, opt_state, bc_actor_params, opp_actor_params,
        group_states, group_obs, group_omni, rng_key,
        curr_lr, kl_bc_coef, freeze_actor,
    ):
        def rollout_body(carry, _):
            g_st, g_ob, g_om, key = carry
            key, act_key, reset_key = jax.random.split(key, 3)

            flat_obs = jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *g_ob)
            flat_omni = jnp.concatenate(g_om, axis=0)
            feats = extract_features_v3_batch(flat_obs)

            pass_logits, play_logits, ret_sum = forward_actor_v3_from_features(params["actor"], feats)
            v_used, v_local, v_omni = forward_critic_v3(
                params["critic"], feats.global_feat, ret_sum, flat_omni, critic_mode
            )

            is_pass = flat_obs.match.phase == PASS
            masked_pass, pass_logp, _, _ = _masked_dist(pass_logits, flat_obs.pass_action_mask)
            masked_play, play_logp, _, play_ent = _masked_dist(play_logits, flat_obs.play_action_mask)

            pass_act = jax.random.categorical(act_key, masked_pass, axis=-1)
            play_act = jax.random.categorical(act_key, masked_play, axis=-1)
            actions = jnp.where(is_pass, pass_act, play_act).astype(jnp.int32)

            chosen_pass_lp = jnp.take_along_axis(pass_logp, pass_act[:, None], axis=-1).squeeze(-1)
            chosen_play_lp = jnp.take_along_axis(play_logp, play_act[:, None], axis=-1).squeeze(-1)
            log_probs = jnp.where(is_pass, chosen_pass_lp, chosen_play_lp)

            next_st, next_ob, next_om = [], [], []
            rew_l, done_l, deal_l, moon_l = [], [], [], []
            for g_idx, ((_, step_fn), st, (lo, hi)) in enumerate(zip(env_groups, g_st, offsets)):
                g_acts = actions[lo:hi]
                r_keys = jax.random.split(jax.random.fold_in(reset_key, g_idx), hi - lo)
                ns, no, nom, rw, dn, dl, sm = step_fn(st, g_acts, opp_actor_params, r_keys)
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

            tr = TransitionV3(
                obs=flat_obs, omni=flat_omni, action=actions, log_prob=log_probs,
                v_used=v_used, v_local=v_local, v_omni=v_omni,
                reward=raw_r / 26.0, done=dones, is_pass=is_pass,
            )
            return (tuple(next_st), tuple(next_ob), tuple(next_om), key), (
                tr, raw_r, deals, moons, play_ent
            )

        (group_states, group_obs, group_omni, rng_key), (
            traj, raw_rewards, deals_done, moons_shot, rollout_play_ent
        ) = jax.lax.scan(
            rollout_body, (group_states, group_obs, group_omni, rng_key), None, length=rollout_steps
        )

        play_mask_f = (~traj.is_pass).astype(jnp.float32)
        mean_play_ent = jnp.sum(rollout_play_ent * play_mask_f) / jnp.maximum(jnp.sum(play_mask_f), 1.0)
        eff_ent_play = jnp.where(mean_play_ent < 0.3, ent_coef_play * 2.0, ent_coef_play)

        flat_last_obs = jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *group_obs)
        flat_last_omni = jnp.concatenate(group_omni, axis=0)
        last_feats = extract_features_v3_batch(flat_last_obs)
        _, _, last_ret = forward_actor_v3_from_features(params["actor"], last_feats)
        last_v, _, _ = forward_critic_v3(
            params["critic"], last_feats.global_feat, last_ret, flat_last_omni, critic_mode
        )

        def gae_body(carry, tr: TransitionV3):
            gae, next_v = carry
            not_done = 1.0 - tr.done.astype(jnp.float32)
            delta = tr.reward + gamma * next_v * not_done - tr.v_used
            gae = delta + gamma * gae_lambda * not_done * gae
            return (gae, tr.v_used), (gae, gae + tr.v_used)

        _, (advantages, returns) = jax.lax.scan(
            gae_body, (jnp.zeros_like(last_v), last_v), traj, reverse=True
        )

        flat_traj = jax.tree.map(lambda x: x.reshape((batch_size, *x.shape[2:])), traj)
        flat_adv = advantages.reshape((batch_size,))
        flat_ret = returns.reshape((batch_size,))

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

                    is_p = mb_tr.is_pass.astype(jnp.float32)
                    is_pl = 1.0 - is_p
                    p_cnt = jnp.maximum(jnp.sum(is_p), 1.0)
                    pl_cnt = jnp.maximum(jnp.sum(is_pl), 1.0)
                    p_mean = jnp.sum(mb_adv * is_p) / p_cnt
                    pl_mean = jnp.sum(mb_adv * is_pl) / pl_cnt
                    p_std = jnp.sqrt(jnp.sum(jnp.square(mb_adv - p_mean) * is_p) / p_cnt + 1e-8)
                    pl_std = jnp.sqrt(jnp.sum(jnp.square(mb_adv - pl_mean) * is_pl) / pl_cnt + 1e-8)
                    norm_adv = jnp.where(
                        mb_tr.is_pass, (mb_adv - p_mean) / p_std, (mb_adv - pl_mean) / pl_std
                    )

                    mb_feats = extract_features_v3_batch(mb_tr.obs)
                    bc_pass_l, bc_play_l, _ = jax.lax.stop_gradient(
                        forward_actor_v3_from_features(bc_actor_params, mb_feats)
                    )
                    _, bc_pass_lp, _, _ = _masked_dist(bc_pass_l, mb_tr.obs.pass_action_mask)
                    _, bc_play_lp, _, _ = _masked_dist(bc_play_l, mb_tr.obs.play_action_mask)

                    def loss_fn(weights):
                        pass_l, play_l, ret_s = forward_actor_v3_from_features(weights["actor"], mb_feats)
                        _, vl_pred, vo_pred = forward_critic_v3(
                            weights["critic"], mb_feats.global_feat, ret_s, mb_tr.omni, critic_mode
                        )
                        _, pass_lp, pass_probs, pass_ent = _masked_dist(pass_l, mb_tr.obs.pass_action_mask)
                        _, play_lp, play_probs, play_ent = _masked_dist(play_l, mb_tr.obs.play_action_mask)

                        safe_play_a = jnp.clip(mb_tr.action, 0, HAND_SIZE - 1)
                        new_pass_lp = jnp.take_along_axis(pass_lp, mb_tr.action[:, None], axis=-1).squeeze(-1)
                        new_play_lp = jnp.take_along_axis(play_lp, safe_play_a[:, None], axis=-1).squeeze(-1)
                        new_lp = jnp.where(mb_tr.is_pass, new_pass_lp, new_play_lp)

                        log_ratio = new_lp - mb_tr.log_prob
                        ratio = jnp.exp(log_ratio)
                        approx_kl = jnp.mean((ratio - 1.0) - log_ratio)

                        surr1 = ratio * norm_adv
                        surr2 = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * norm_adv
                        step_w = jnp.where(mb_tr.is_pass, pass_loss_weight, 1.0)
                        pg_loss = -jnp.mean(step_w * jnp.minimum(surr1, surr2))

                        vl_clip = mb_tr.v_local + jnp.clip(vl_pred - mb_tr.v_local, -clip_eps, clip_eps)
                        vf_local = 0.5 * jnp.mean(
                            jnp.maximum(jnp.square(vl_pred - mb_ret), jnp.square(vl_clip - mb_ret))
                        )
                        vo_clip = mb_tr.v_omni + jnp.clip(vo_pred - mb_tr.v_omni, -clip_eps, clip_eps)
                        vf_omni = 0.5 * jnp.mean(
                            jnp.maximum(jnp.square(vo_pred - mb_ret), jnp.square(vo_clip - mb_ret))
                        )
                        vf_loss = vf_local + vf_omni

                        ent_bonus = jnp.mean(
                            jnp.where(mb_tr.is_pass, ent_coef_pass * pass_ent, eff_ent_play * play_ent)
                        )
                        kl_pass = jnp.sum(
                            pass_probs * jnp.where(mb_tr.obs.pass_action_mask, pass_lp - bc_pass_lp, 0.0),
                            axis=-1,
                        )
                        kl_play = jnp.sum(
                            play_probs * jnp.where(mb_tr.obs.play_action_mask, play_lp - bc_play_lp, 0.0),
                            axis=-1,
                        )
                        kl_bc = jnp.mean(jnp.where(mb_tr.is_pass, kl_pass, kl_play))

                        total = pg_loss + vf_coef * vf_loss - ent_bonus + kl_bc_coef * kl_bc
                        return total, (pg_loss, vf_local, vf_omni, approx_kl)

                    (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(p)
                    actor_scale = jnp.where(freeze_actor, 0.0, 1.0)
                    grads = {
                        "actor": jax.tree.map(lambda g: g * actor_scale, grads["actor"]),
                        "critic": grads["critic"],
                    }
                    p, opt = adam_update(p, grads, opt, lr=curr_lr)
                    return (p, opt), (loss, *aux)

                (p_out, opt_out), m = jax.lax.scan(mb_step, (curr_params, curr_opt), mb_indices)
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
            ppo_epoch, (params, opt_state, rng_key, jnp.asarray(False)), None, length=ppo_epochs
        )

        lo0, hi0 = offsets[0]
        g0_pen = -jnp.sum(raw_rewards[:, lo0:hi0]) / jnp.maximum(jnp.sum(deals_done[:, lo0:hi0]), 1)
        all_pen = -jnp.sum(raw_rewards) / jnp.maximum(jnp.sum(deals_done), 1)
        moon_rate = jnp.sum(moons_shot) / jnp.maximum(jnp.sum(deals_done), 1)

        metrics = (
            g0_pen, all_pen, jnp.sum(deals_done), moon_rate, mean_play_ent,
            jnp.mean(ep_metrics[1]), jnp.mean(ep_metrics[2]), jnp.mean(ep_metrics[3]), jnp.mean(ep_metrics[4]),
        )
        return params, opt_state, group_states, group_obs, group_omni, rng_key, metrics

    return train_iteration


# ---------------------------------------------------------------------------
# 6. League-Aligned Greedy Evaluator (vs hyunwoo-jung or rule-hard)
# ---------------------------------------------------------------------------


def make_greedy_evaluator_v3(
    opp_kind: str, external_sub: heart.Submission | None = None, num_envs: int = 128, steps: int = 140
):
    reset_batch, step_batch = make_batched_pool_ops_v3(opp_kind, external_sub=external_sub)

    @jax.jit
    def evaluate(actor_params, key):
        r_keys = jax.random.split(key, num_envs)
        seats = jnp.arange(num_envs, dtype=jnp.int32) % NUM_PLAYERS
        states, obs, _ = reset_batch(r_keys, seats, actor_params)

        def body(carry, step_i):
            st, ob = carry
            pass_l, play_l = forward_actor_v3(actor_params, ob)
            p_act = jnp.argmax(jnp.where(ob.pass_action_mask, pass_l, -1e9), axis=-1).astype(jnp.int32)
            pl_act = jnp.argmax(jnp.where(ob.play_action_mask, play_l, -1e9), axis=-1).astype(jnp.int32)
            acts = jnp.where(ob.match.phase == PASS, p_act, pl_act)
            rk = jax.random.split(jax.random.fold_in(key, step_i + 1000), num_envs)
            ns, no, _, rew, _, dl, sm = step_batch(st, acts, actor_params, rk)
            return (ns, no), (rew, dl, sm)

        _, (rews, deals, moons) = jax.lax.scan(body, (states, obs), jnp.arange(steps))
        pen = -jnp.sum(rews) / jnp.maximum(jnp.sum(deals), 1)
        m_rate = jnp.sum(moons) / jnp.maximum(jnp.sum(deals), 1)
        return pen, m_rate, jnp.sum(deals)

    return evaluate


# ---------------------------------------------------------------------------
# 7. Main CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train HEART v3: Trick-History Multi-Scale Retention + SwiGLU Set Transformer + Strong RL League."
    )
    parser.add_argument("--bc-steps", type=int, default=40)
    parser.add_argument("--bc-lr", type=float, default=1e-3)
    parser.add_argument("--critic-warmup", type=int, default=20)
    parser.add_argument("--bc-kl-init", type=float, default=0.05)
    parser.add_argument("--bc-kl-iters", type=int, default=150)
    parser.add_argument("--critic-mode", type=str, default="dual", choices=("local", "central", "dual"))
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--total-envs", type=int, default=256)
    parser.add_argument("--rollout-steps", type=int, default=56)
    parser.add_argument("--lr-start", type=float, default=3e-4)
    parser.add_argument("--lr-end", type=float, default=8e-5)
    parser.add_argument("--snapshot-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="submissions/my-v3-retnet")
    parser.add_argument("--name", type=str, default="retnet-slot-v3")
    parser.add_argument(
        "--description",
        type=str,
        default="Trick-History Multi-Scale Retention + SwiGLU 2L Play Set Transformer + Dual Critic League PPO",
    )
    parser.add_argument("--eval-league", action="store_true")
    args = parser.parse_args()

    print(
        f"[HEART v3 RetNet] Devices: {jax.devices()} | Critic: {args.critic_mode} | "
        f"BC: {args.bc_steps} | Warmup: {args.critic_warmup} | Iters: {args.iterations}"
    )
    key = jax.random.key(args.seed)
    key, init_key, reset_key = jax.random.split(key, 3)

    params = init_params_v3(init_key)
    act_cnt = sum(x.size for x in jax.tree.leaves(params["actor"]))
    crt_cnt = sum(x.size for x in jax.tree.leaves(params["critic"]))
    print(f"[HEART v3 RetNet] Actor Params: {act_cnt:,} | Critic Params: {crt_cnt:,} (0 FLOPs at eval)")

    # Load external RL sparring partners if available
    hj_path = Path("submissions/hyunwoo-jung/entry.bin")
    zye_path = Path("submissions/calmdown-zye/entry.bin")
    hj_sub = heart.load_submission(hj_path.read_bytes(), "hyunwoo-jung") if hj_path.exists() else None
    zye_sub = heart.load_submission(zye_path.read_bytes(), "calmdown-zye") if zye_path.exists() else None

    # Strong RL League Pool: 75% Strong RL + 25% Rule Anchors
    unit = args.total_envs // 8
    group_specs = []
    if hj_sub is not None:
        group_specs.append(("hyunwoo-jung", make_batched_pool_ops_v3("external", hj_sub), unit * 2))
    else:
        group_specs.append(("rule-hard-extra", make_batched_pool_ops_v3("rule-hard"), unit * 2))

    if zye_sub is not None:
        group_specs.append(("calmdown-zye", make_batched_pool_ops_v3("external", zye_sub), unit))
    else:
        group_specs.append(("rule-medium", make_batched_pool_ops_v3("rule-medium"), unit))

    group_specs.append(("rule-hard", make_batched_pool_ops_v3("rule-hard"), unit))
    group_specs.append(("custom-heuristic", make_batched_pool_ops_v3("custom-heuristic"), unit))
    used = sum(s[2] for s in group_specs)
    group_specs.append(("self-play", make_batched_pool_ops_v3("self-play"), args.total_envs - used))

    group_names = tuple(s[0] for s in group_specs)
    env_groups = tuple(s[1] for s in group_specs)
    group_sizes = tuple(s[2] for s in group_specs)

    opp_actor = jax.tree.map(jnp.array, params["actor"])
    init_st, init_ob, init_om = [], [], []
    for g_idx, ((reset_fn, _), sz) in enumerate(zip(env_groups, group_sizes)):
        r_keys = jax.random.split(jax.random.fold_in(reset_key, g_idx), sz)
        seats = jnp.arange(sz, dtype=jnp.int32) % NUM_PLAYERS
        st, ob, om = reset_fn(r_keys, seats, opp_actor)
        init_st.append(st)
        init_ob.append(ob)
        init_om.append(om)
    group_states = tuple(init_st)
    group_obs = tuple(init_ob)
    group_omni = tuple(init_om)

    start_time = time.perf_counter()

    # --- Stage 1: BC Warm-Start ---
    if args.bc_steps > 0:
        print(f"\n[Stage 1: Behavioral Cloning] {args.bc_steps} steps...")
        bc_opt = adam_init(params["actor"])
        bc_step = make_bc_step_v3(env_groups, bc_rollout_steps=28, bc_lr=args.bc_lr)
        for s_idx in range(1, args.bc_steps + 1):
            (
                params["actor"], bc_opt, group_states, group_obs, group_omni, key, bc_loss, bc_acc
            ) = bc_step(params["actor"], bc_opt, group_states, group_obs, group_omni, key)
            if s_idx == 1 or s_idx % 10 == 0 or s_idx == args.bc_steps:
                print(
                    f"  BC {s_idx:3d}/{args.bc_steps} | CE Loss: {float(bc_loss):.4f} | "
                    f"Acc: {float(bc_acc)*100:5.1f}% | Time: {time.perf_counter() - start_time:5.1f}s"
                )

    bc_actor_params = jax.tree.map(jnp.array, params["actor"])
    snapshot_pool: list[dict] = [jax.tree.map(jnp.array, params["actor"])]
    max_snapshots = 6

    # --- Stage 2: Strong RL League PPO ---
    print(f"\n[Stage 2: Strong RL League PPO] Groups: {dict(zip(group_names, group_sizes))}")
    ppo_opt = adam_init(params)
    ppo_step = make_ppo_step_v3(
        env_groups=env_groups,
        group_sizes=group_sizes,
        rollout_steps=args.rollout_steps,
        critic_mode=args.critic_mode,
        gamma=1.0,
        gae_lambda=0.95,
    )

    # Evaluate greedy argmax against BOTH hyunwoo-jung (primary selection!) and rule-hard
    eval_hj = (
        make_greedy_evaluator_v3("external", hj_sub, num_envs=128, steps=140)
        if hj_sub is not None
        else make_greedy_evaluator_v3("rule-hard", num_envs=128, steps=140)
    )
    eval_hard = make_greedy_evaluator_v3("rule-hard", num_envs=128, steps=140)

    best_eval_score = float("inf")
    best_actor_params = jax.tree.map(jnp.array, params["actor"])

    for it in range(1, args.iterations + 1):
        opp_actor = snapshot_pool[(it - 1) % len(snapshot_pool)]
        freeze_actor = jnp.asarray(it <= args.critic_warmup)

        progress = min(1.0, max(0.0, (it - args.critic_warmup) / max(1, args.iterations - args.critic_warmup)))
        curr_lr = jnp.asarray(
            args.lr_end + 0.5 * (args.lr_start - args.lr_end) * (1.0 + np.cos(np.pi * progress)),
            dtype=jnp.float32,
        )
        if args.bc_steps > 0 and args.bc_kl_iters > 0:
            kl_prog = min(1.0, max(0.0, (it - args.critic_warmup) / float(args.bc_kl_iters)))
            kl_bc_coef = jnp.asarray(args.bc_kl_init * (1.0 - kl_prog), dtype=jnp.float32)
        else:
            kl_bc_coef = jnp.asarray(0.0, dtype=jnp.float32)

        params, ppo_opt, group_states, group_obs, group_omni, key, metrics = ppo_step(
            params, ppo_opt, bc_actor_params, opp_actor,
            group_states, group_obs, group_omni, key,
            curr_lr, kl_bc_coef, freeze_actor,
        )
        g0_pen, all_pen, deals_cnt, moon_rate, play_ent, pg_l, vf_loc, vf_omn, kl_val = (
            float(x) for x in metrics
        )

        if args.snapshot_every > 0 and it > args.critic_warmup and it % args.snapshot_every == 0:
            snapshot_pool.append(jax.tree.map(jnp.array, params["actor"]))
            if len(snapshot_pool) > max_snapshots:
                snapshot_pool.pop(0)

        if it == 1 or it == args.critic_warmup or it % 20 == 0 or it == args.iterations:
            tag = "[WARMUP]" if it <= args.critic_warmup else "        "
            print(
                f"  Iter {it:4d}/{args.iterations} {tag} | "
                f"vs{group_names[0][:6]}: {g0_pen:5.2f} | Pool: {all_pen:5.2f} | "
                f"Ent: {play_ent:4.2f} | KL: {kl_val:.4f} | "
                f"VF(loc/omn): {vf_loc:.3f}/{vf_omn:.3f} | "
                f"Moon: {moon_rate*100:4.2f}% | Time: {time.perf_counter() - start_time:6.1f}s"
            )

        if args.eval_every > 0 and (it % args.eval_every == 0 or it == args.iterations):
            hj_pen, hj_moon, _ = eval_hj(params["actor"], jax.random.key(999))
            hd_pen, hd_moon, _ = eval_hard(params["actor"], jax.random.key(999))
            # Composite greedy score weighted 70% vs strong RL (hyunwoo-jung) + 30% vs rule-hard
            score = 0.7 * float(hj_pen) + 0.3 * float(hd_pen)
            marker = ""
            if score < best_eval_score:
                best_eval_score = score
                best_actor_params = jax.tree.map(jnp.array, params["actor"])
                marker = " *BEST*"
            print(
                f"    --> [Greedy Eval @ {it}] vsHJ: {float(hj_pen):5.3f} (Moon {float(hj_moon)*100:4.2f}%) | "
                f"vsHard: {float(hd_pen):5.3f} (Moon {float(hd_moon)*100:4.2f}%) | Score: {score:5.3f}{marker}"
            )

    # --- Stage 3: Export & Official League Evaluation ---
    out_path = Path(args.output_dir)
    entry = heart.save_submission(
        make_exportable_policy_v3(best_actor_params),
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
        print("\n[Stage 3: Official League Evaluation]")
        entries = [
            entry,
            make_rule_submission("hard"),
            make_rule_submission("medium"),
            make_rule_submission("easy"),
            make_custom_heuristic_submission(),
        ]
        for sub_name in ("hyunwoo-jung", "calmdown-zye", "my-v2-large", "my-v2-agent", "my-ppo-sp-agent"):
            sub_bin = Path("submissions") / sub_name / "entry.bin"
            if sub_bin.exists() and sub_bin.parent.resolve() != out_path.resolve():
                entries.append(heart.load_submission(sub_bin.read_bytes(), sub_name))

        standings = heart.run_league(entries, lineups=256, rounds=4, seed=0)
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
