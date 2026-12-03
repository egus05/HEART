"""HEART (classic-v0) v5 Flagship: 17-Token Looped Modern Transformer + Gen-2 Omni-OPD.

Integrates key innovations from "Efficient and Modern Transformers" with our
Born-Again (Gen-2) Omniscient On-Policy Distillation + Self-Play League strategy:

  1. Zero-Waste Active-Phase Unified Backbone:
     Eliminates the 2x FLOPs waste of running separate Play and Pass Transformers.
     Selects active hand slots (`pass_hand_cards` in PASS, `play_hand_cards` in PLAY)
     in the Prelude so 100% of our ~4.65M FLOPs budget powers ONE deep backbone.
  2. 17-Token Card-Player Graph (`13 Card Tokens + 4 Relative Player Seat Tokens`):
     Cards directly attend to each opponent seat's voids, penalties, match score,
     moon threat, and current-trick play.
  3. Looped Modern Transformer (`Prelude -> Recurrent Block x L -> Coda`):
     - Shared-KV Multi-Query Attention (MQA, p.45) to cut projection FLOPs by ~35%
     - Learned Attention Sink (`gpt-oss`, p.57) to suppress noise when few cards remain
     - Query-Dependent Sigmoid Gated Attention (p.58)
     - SwiGLU FFN (p.48-50) for exact single-layer multiplicative feature interactions
     - Input Injection + GLM-5.4 Per-Loop Damping Gate (p.51) across `L=4` recurrent loops
     - Spike-No-More `1 / sqrt(2L)` residual initialization (p.53-56)
  4. Gen-2 Super-Teacher + Live Self-Play League:
     Trains a 2nd-generation Omniscient Looped Teacher against `hyunwoo-jung` +
     `my-opd-long` + `calmdown-zye`, then distills into the private Looped Student
     via Trick-Progressive 3-Phase OPD -> Dual-Critic PPO with Live Self-Play!
"""

from __future__ import annotations

import argparse
import pickle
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
    ClassicState,
    observe_classic,
)
from heart.classic_single_agent import ClassicSingleAgentObservation
from train_v2 import (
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
    forward_critic,
    make_custom_heuristic_submission,
    make_rule_submission,
)
from train_v3 import _where_batch, make_batched_pool_ops_v3


# ---------------------------------------------------------------------------
# 1. Unified 17-Token Feature Extraction (13 Active Cards + 4 Relative Players)
# ---------------------------------------------------------------------------


class LoopedFeatures(NamedTuple):
    global_feat: jax.Array  # [B, 378]
    tokens_17: jax.Array  # [B, 17, 20] (13 active cards + 4 relative seats)
    valid_17: jax.Array  # [B, 17] bool
    pass_combo_feat: jax.Array  # [B, 286, 4]
    active_cards: jax.Array  # [B, 13] int8


def _extract_looped_single(obs: ClassicSingleAgentObservation) -> LoopedFeatures:
    game = obs.match.game
    me = game.player.astype(jnp.int32)
    rel_seats = (me + jnp.arange(NUM_PLAYERS, dtype=jnp.int32)) % NUM_PLAYERS
    is_pass = obs.match.phase == PASS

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
    safe_hist = jnp.clip(hist.astype(jnp.int32), 0, NUM_CARDS - 1)
    played_history = (
        jnp.zeros((NUM_CARDS,), dtype=jnp.float32)
        .at[safe_hist]
        .max((hist >= 0).astype(jnp.float32))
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

    # 4x4 Void Matrix
    first_trick_cards = game.trick_history[0]
    safe_first = jnp.clip(first_trick_cards.astype(jnp.int32), 0, NUM_CARDS - 1)
    t0_led_suit = CARD_SUITS[safe_first[0]]
    t0_same_suit = (first_trick_cards >= 0) & (CARD_SUITS[safe_first] == t0_led_suit)
    t0_winner_offset = jnp.argmax(
        jnp.where(t0_same_suit, CARD_RANKS[safe_first], -1)
    ).astype(jnp.int32)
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
    safe_hist_cards = jnp.clip(hist_cards.astype(jnp.int32), 0, NUM_CARDS - 1)
    hist_suits = CARD_SUITS[safe_hist_cards]
    hist_led_suits = hist_suits[:, 0:1]
    hist_showed_void = (hist_cards >= 0) & (hist_suits != hist_led_suits)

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
    rel_voids_mat = void_matrix[rel_seats]  # (4, 4)
    rel_voids = rel_voids_mat.reshape(-1)  # (16,)

    # Global 378 features
    trick_idx_norm = game.trick_index.astype(jnp.float32) / 12.0
    pos_onehot = jax.nn.one_hot(game.trick_position, NUM_PLAYERS)
    hearts_broken = game.hearts_broken.astype(jnp.float32)
    is_pass_f = is_pass.astype(jnp.float32)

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

    # Exact 378-dim global_feat (compatible with Dual-Critic forward_critic):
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
                    is_pass_f,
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

    # --- Active 13 Card Tokens (20 dims each) ---
    # Zero-Waste Unified Backbone: select pass_hand_cards in PASS, play_hand_cards in PLAY!
    active_cards = jnp.where(is_pass, obs.pass_hand_cards, obs.play_hand_cards)
    active_legal = jnp.where(
        is_pass, jnp.ones((HAND_SIZE,), dtype=jnp.bool_), obs.play_action_mask
    )
    valid_cards = active_cards >= 0
    safe_c = jnp.clip(active_cards.astype(jnp.int32), 0, NUM_CARDS - 1)
    suits = CARD_SUITS[safe_c]
    ranks = CARD_RANKS[safe_c].astype(jnp.float32)

    same_suit_mat = CARD_SUITS[None, :] == suits[:, None]
    lower_mat = same_suit_mat & (CARD_RANKS[None, :] < ranks[:, None])
    higher_mat = same_suit_mat & (CARD_RANKS[None, :] > ranks[:, None])

    card_tokens = jnp.concatenate(
        [
            jax.nn.one_hot(suits, NUM_SUITS),  # 4
            (ranks / 12.0)[:, None],  # 1
            (safe_c == QUEEN_OF_SPADES).astype(jnp.float32)[:, None],  # 1
            (safe_c == TWO_OF_CLUBS).astype(jnp.float32)[:, None],  # 1
            (suits == HEARTS).astype(jnp.float32)[:, None],  # 1
            POINT_CARD_MASK[safe_c].astype(jnp.float32)[:, None],  # 1
            ((suits == SPADES) & (ranks >= 10)).astype(jnp.float32)[:, None],  # 1
            (has_led_card & (suits == curr_led_suit)).astype(jnp.float32)[:, None],  # 1
            (has_led_card & (suits == curr_led_suit) & (ranks > curr_high_rank)).astype(
                jnp.float32
            )[:, None],  # 1
            (has_led_card & (suits == curr_led_suit) & (ranks < curr_high_rank)).astype(
                jnp.float32
            )[:, None],  # 1
            (jnp.sum(lower_mat * unseen[None, :], axis=1) / 13.0)[:, None],  # 1
            (jnp.sum(higher_mat * unseen[None, :], axis=1) / 13.0)[:, None],  # 1
            (jnp.sum(same_suit_mat * my_hand[None, :], axis=1) / 13.0)[:, None],  # 1
            rcvd_mask[safe_c][:, None],  # 1 (was received in pass!)
            jnp.ones((HAND_SIZE, 1), dtype=jnp.float32),  # 1 (token_type = CARD)
            valid_cards.astype(jnp.float32)[:, None],  # 1
            active_legal.astype(jnp.float32)[:, None],  # 1
        ],
        axis=-1,
    )  # (13, 20)

    # --- 4 Relative Player Seat Tokens [me, left, across, right] (20 dims each) ---
    # Map current trick card played by each relative seat
    rel_pos_in_curr = (rel_seats - game.leader.astype(jnp.int32)) % NUM_PLAYERS  # (4,)
    seat_curr_raw = curr_trick[rel_pos_in_curr]  # (4,)
    seat_played_curr = seat_curr_raw >= 0
    seat_safe_curr = jnp.clip(seat_curr_raw.astype(jnp.int32), 0, NUM_CARDS - 1)
    seat_curr_suit = jnp.where(
        seat_played_curr[:, None],
        jax.nn.one_hot(CARD_SUITS[seat_safe_curr], NUM_SUITS),
        0.0,
    )  # (4, 4)
    seat_curr_rank = jnp.where(
        seat_played_curr, (CARD_RANKS[seat_safe_curr].astype(jnp.float32) + 1.0) / 13.0, 0.0
    )[:, None]  # (4, 1)
    seat_curr_pt = jnp.where(
        seat_played_curr, POINT_CARD_MASK[seat_safe_curr].astype(jnp.float32), 0.0
    )[:, None]  # (4, 1)

    # Is this relative seat the pass recipient?
    pass_target_rel = jnp.array([1, 3, 2, 0], dtype=jnp.int32)[obs.match.pass_direction]
    is_pass_target = (
        (obs.match.pass_direction < 3) & (jnp.arange(4) == pass_target_rel)
    ).astype(jnp.float32)[:, None]
    score_gap = (rel_match_scores - jnp.min(rel_match_scores))[:, None]

    player_tokens = jnp.concatenate(
        [
            jnp.eye(NUM_PLAYERS, dtype=jnp.float32),  # 4 (rel seat ID)
            rel_voids_mat,  # 4 (known suit voids)
            rel_penalties[:, None],  # 1
            rel_match_scores[:, None],  # 1
            score_gap,  # 1 (endgame gap to 1st place!)
            rel_hand_sizes[:, None],  # 1
            moon_threat_rel[:, None],  # 1
            seat_curr_suit,  # 4
            seat_curr_rank,  # 1
            seat_curr_pt + is_pass_target * 0.5,  # 1
            jnp.zeros((NUM_PLAYERS, 1), dtype=jnp.float32),  # 1 (token_type = PLAYER)
        ],
        axis=-1,
    )  # (4, 20)

    tokens_17 = jnp.concatenate([card_tokens, player_tokens], axis=0)  # (17, 20)
    valid_17 = jnp.concatenate(
        [valid_cards, jnp.ones((NUM_PLAYERS,), dtype=jnp.bool_)], axis=0
    )  # (17,)

    # Pass 286x4 Combo Features (computed on active_cards; used when phase == PASS)
    combos = PASS_COMBINATIONS.astype(jnp.int32)
    pass_suits = CARD_SUITS[safe_c]
    pass_ranks = CARD_RANKS[safe_c].astype(jnp.float32)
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

    return LoopedFeatures(
        global_feat=global_feat,
        tokens_17=tokens_17,
        valid_17=valid_17,
        pass_combo_feat=pass_combo_feat,
        active_cards=active_cards,
    )


extract_looped_batch = jax.vmap(_extract_looped_single)


def _build_omni_17_tokens_single(active_cards: jax.Array, omni_feat: jax.Array) -> jax.Array:
    """Build 6-dim omniscient augmentation for all 17 tokens (13 cards + 4 players)."""
    opp_hands = omni_feat[: 3 * NUM_CARDS].reshape((3, NUM_CARDS))  # [left, across, right]
    safe_c = jnp.clip(active_cards.astype(jnp.int32), 0, NUM_CARDS - 1)
    suits = CARD_SUITS[safe_c]
    ranks = CARD_RANKS[safe_c]

    same_suit = (CARD_SUITS[None, :] == suits[:, None]).astype(jnp.float32)
    higher_same = (
        (CARD_SUITS[None, :] == suits[:, None]) & (CARD_RANKS[None, :] > ranks[:, None])
    ).astype(jnp.float32)

    opp_suit_cnts = same_suit @ opp_hands.T  # (13, 3)
    opp_higher_cnts = (higher_same @ opp_hands.T) / 13.0  # (13, 3)
    opp_true_void = (opp_suit_cnts < 0.5).astype(jnp.float32)  # (13, 3)
    card_omni = jnp.concatenate([opp_higher_cnts, opp_true_void], axis=-1) * (
        active_cards >= 0
    ).astype(jnp.float32)[:, None]  # (13, 6)

    # For the 4 player tokens [me, left, across, right]: exact suit counts & Q♠/high-spade ownership
    me_zeros = jnp.zeros((1, 6), dtype=jnp.float32)
    opp_suit_dist = jnp.stack(
        [jnp.sum(opp_hands * (CARD_SUITS == s)[None, :], axis=1) / 13.0 for s in range(4)],
        axis=-1,
    )  # (3, 4)
    opp_has_qs = opp_hands[:, QUEEN_OF_SPADES : QUEEN_OF_SPADES + 1]  # (3, 1)
    opp_high_hearts = (
        jnp.sum(opp_hands * ((CARD_SUITS == HEARTS) & (CARD_RANKS >= 9))[None, :], axis=1, keepdims=True)
        / 5.0
    )  # (3, 1)
    player_omni = jnp.concatenate(
        [me_zeros, jnp.concatenate([opp_suit_dist, opp_has_qs, opp_high_hearts], axis=-1)],
        axis=0,
    )  # (4, 6)
    return jnp.concatenate([card_omni, player_omni], axis=0)  # (17, 6)


build_omni_17_batch = jax.vmap(_build_omni_17_tokens_single)


# ---------------------------------------------------------------------------
# 2. Modern Looped Transformer (MQA + Sink + Gated Attn + SwiGLU + Damping)
# ---------------------------------------------------------------------------


def _init_recurrent_core(key: jax.Array, dim: int, ffn_dim: int, num_loops: int) -> dict:
    """Shared Recurrent Block R with Spike-No-More 1/sqrt(2*num_loops) scaling."""
    ks = jax.random.split(key, 10)
    res_scale = 1.0 / float(np.sqrt(2.0 * num_loops))
    head_dim = dim // 4  # 4 Query heads, 1 Shared MQA KV head

    return {
        "ln1": _init_ln(dim),
        "q_proj": _init_linear(ks[0], dim, dim, scale=1.0),
        "kv_proj": _init_linear(ks[1], dim, head_dim * 2, scale=1.0),  # MQA (1 KV head!)
        "attn_gate": _init_linear(ks[2], dim, dim, scale=1.0),  # Gated Attention (p.58)
        "sink_logit": jnp.zeros((4,), dtype=jnp.float32),  # Learned Attention Sink (p.57)
        "o_proj": _init_linear(ks[3], dim, dim, scale=res_scale),  # Spike-No-More (p.56)
        "ln2": _init_ln(dim),
        "gate_up": _init_linear(ks[4], dim, ffn_dim * 2, scale=jnp.sqrt(2.0)),  # SwiGLU (p.49)
        "down": _init_linear(ks[5], ffn_dim, dim, scale=res_scale),  # Spike-No-More
    }


def _apply_recurrent_step(
    x: jax.Array,
    e_prelude: jax.Array,
    valid_17: jax.Array,
    core: dict,
    inj_alpha: jax.Array,
    damp_ln: dict,
    damp_lin: dict,
) -> jax.Array:
    """One recurrent loop pass with Input Injection + MQA/Sink/Gate + SwiGLU + GLM-5.4 Damping."""
    bsz, seq_len, dim = x.shape
    num_heads = 4
    head_dim = dim // num_heads

    # 1. Input Injection from Prelude embedding `e` (p.51)
    u = x + inj_alpha * e_prelude

    # 2. Pre-LN MQA + Learned Attention Sink + Query-Dependent Sigmoid Gate
    h = _layer_norm(u, core["ln1"])
    q = _linear(h, core["q_proj"]).reshape((bsz, seq_len, num_heads, head_dim))
    kv = _linear(h, core["kv_proj"]).reshape((bsz, seq_len, 2, head_dim))
    k, v = kv[:, :, 0], kv[:, :, 1]  # [B, 17, Dh] shared across all 4 query heads!

    scores = jnp.einsum("bshd,btd->bhst", q, k) / jnp.sqrt(float(head_dim))  # [B, 4, 17, 17]
    eye = jnp.eye(seq_len, dtype=jnp.bool_)[None, None, :, :]
    scores = jnp.where(valid_17[:, None, None, :] | eye, scores, -1e9)

    # Learned Attention Sink (p.57): append sink_logit[h] with value = 0
    sink = jnp.broadcast_to(core["sink_logit"][None, :, None, None], (bsz, num_heads, seq_len, 1))
    scores_with_sink = jnp.concatenate([scores, sink], axis=-1)  # [B, 4, 17, 18]
    attn_all = jax.nn.softmax(scores_with_sink, axis=-1)
    attn = attn_all[:, :, :, :seq_len]  # Drop sink weight -> implicit 0 value!

    out = jnp.einsum("bhst,btd->bshd", attn, v).reshape((bsz, seq_len, dim))
    # Gated Attention (p.58): query-dependent sigmoid gate suppresses noisy heads
    out = jax.nn.sigmoid(_linear(h, core["attn_gate"])) * out
    mid = u + _linear(out, core["o_proj"])

    # 3. Pre-LN SwiGLU FFN (p.49)
    h2 = _layer_norm(mid, core["ln2"])
    gu = _linear(h2, core["gate_up"])
    gate, up = jnp.split(gu, 2, axis=-1)
    h_block = mid + _linear(jax.nn.silu(gate) * up, core["down"])

    # 4. GLM-5.4 Damping Gate (p.51): x_j = x_{j-1} + beta_j * (h_j - x_{j-1})
    beta = jax.nn.sigmoid(_linear(_layer_norm(x, damp_ln), damp_lin))
    return x + beta * (h_block - x)


def init_looped_actor(
    key: jax.Array,
    is_omni: bool = False,
    global_hidden: int = 320,
    dim: int = 64,
    ffn_dim: int = 128,
    num_loops: int = 4,
) -> dict:
    ks = jax.random.split(key, 16 + num_loops)
    d_global = 378 + (312 if is_omni else 0)
    d_tok = 20 + (6 if is_omni else 0)
    d_combo = 4

    return {
        "num_loops": num_loops,
        # Prelude P(x)
        "g_fc1": _init_linear(ks[0], d_global, global_hidden, scale=jnp.sqrt(2.0)),
        "g_ln1": _init_ln(global_hidden),
        "g_fc2": _init_linear(ks[1], global_hidden, dim, scale=1.0),
        "tok_in": _init_linear(ks[2], d_tok, dim, scale=1.0),
        "prelude_ln": _init_ln(dim),
        # Recurrent Shared Block R + Per-Loop Injection & Damping Gates
        "core": _init_recurrent_core(ks[3], dim, ffn_dim, num_loops),
        "inj_alphas": tuple(
            jnp.asarray(0.5 if i > 0 else 0.0, dtype=jnp.float32) for i in range(num_loops)
        ),
        "damp_lns": tuple(_init_ln(dim) for _ in range(num_loops)),
        "damp_lins": tuple(_init_linear(ks[12 + i], dim, dim, scale=0.5) for i in range(num_loops)),
        # Coda C(x_L)
        "coda_ln": _init_ln(dim),
        "play_out1": _init_linear(ks[4], dim * 2, dim, scale=jnp.sqrt(2.0)),
        "play_out2": _init_linear(ks[5], dim, 1, scale=0.01),
        "pass_emb": _init_linear(ks[6], dim * 2, 24, scale=jnp.sqrt(2.0)),
        "pass_slot_score": _init_linear(ks[7], 24, 1, scale=0.05),
        "pass_combo_w": _init_linear(ks[8], 24 + d_combo, 1, scale=0.05),
        # Teacher-only Value Head (unused in Student Actor)
        "v_fc1": _init_linear(ks[9], dim * 2, 256, scale=jnp.sqrt(2.0)) if is_omni else None,
        "v_out": _init_linear(ks[10], 256, 1, scale=0.1) if is_omni else None,
    }


def init_student_v5(
    key: jax.Array, dim: int = 64, ffn_dim: int = 128, num_loops: int = 4
) -> dict:
    ka, kc = jax.random.split(key)
    cks = jax.random.split(kc, 6)
    actor = init_looped_actor(ka, is_omni=False, global_hidden=320, dim=dim, ffn_dim=ffn_dim, num_loops=num_loops)
    # Remove None leaves so JAX tree utilities stay clean
    actor = {k: v for k, v in actor.items() if v is not None and k != "num_loops"}
    critic = {
        "vl_fc1": _init_linear(cks[0], 378, 512, scale=jnp.sqrt(2.0)),
        "vl_fc2": _init_linear(cks[1], 512, 256, scale=jnp.sqrt(2.0)),
        "vl_out": _init_linear(cks[2], 256, 1, scale=0.1),
        "vo_fc1": _init_linear(cks[3], 378 + 312, 512, scale=jnp.sqrt(2.0)),
        "vo_fc2": _init_linear(cks[4], 512, 256, scale=jnp.sqrt(2.0)),
        "vo_out": _init_linear(cks[5], 256, 1, scale=0.1),
    }
    return {"actor": actor, "critic": critic}


def init_teacher_v5(key: jax.Array, dim: int = 80, ffn_dim: int = 160, num_loops: int = 4) -> dict:
    t = init_looped_actor(key, is_omni=True, global_hidden=384, dim=dim, ffn_dim=ffn_dim, num_loops=num_loops)
    return {k: v for k, v in t.items() if k != "num_loops"}


def _forward_looped_backbone(params: dict, g_in: jax.Array, tok_in: jax.Array, feats: LoopedFeatures):
    # Prelude: unit-variance normalized embedding `e` (Spike-No-More Idea 1, p.53)
    g = jax.nn.silu(_layer_norm(_linear(g_in, params["g_fc1"]), params["g_ln1"]))
    g_ctx = _linear(g, params["g_fc2"])[:, None, :]  # [B, 1, D]
    e = _layer_norm(_linear(tok_in, params["tok_in"]) + g_ctx, params["prelude_ln"])  # [B, 17, D]

    # Recurrent Loops x L
    x = e
    for inj_a, d_ln, d_lin in zip(params["inj_alphas"], params["damp_lns"], params["damp_lins"]):
        x = _apply_recurrent_step(x, e, feats.valid_17, params["core"], inj_a, d_ln, d_lin)

    # Coda
    x_norm = _layer_norm(x, params["coda_ln"])
    cards_h = x_norm[:, :13, :]  # [B, 13, D]
    me_h = x_norm[:, 13:14, :]  # [B, 1, D] (refined 'me' player state!)
    paired = jnp.concatenate([cards_h, jnp.broadcast_to(me_h, cards_h.shape)], axis=-1)  # [B, 13, 2D]

    # Play logits (13)
    play_h = jax.nn.silu(_linear(paired, params["play_out1"]))
    play_logits = _linear(play_h, params["play_out2"]).squeeze(-1)

    # Pass logits (286)
    pass_emb = jax.nn.silu(_linear(paired, params["pass_emb"]))  # [B, 13, 24]
    slot_score = _linear(pass_emb, params["pass_slot_score"]).squeeze(-1)
    combos = PASS_COMBINATIONS.astype(jnp.int32)
    base_triple = jnp.sum(slot_score[:, combos], axis=-1)
    triple_sum = jnp.sum(pass_emb[:, combos, :], axis=2)
    combo_in = jnp.concatenate([jax.nn.tanh(triple_sum), feats.pass_combo_feat], axis=-1)
    pass_logits = base_triple + _linear(combo_in, params["pass_combo_w"]).squeeze(-1)
    return pass_logits, play_logits, x_norm


def forward_student_v5(actor_params: dict, feats: LoopedFeatures) -> tuple[jax.Array, jax.Array]:
    p_l, pl_l, _ = _forward_looped_backbone(actor_params, feats.global_feat, feats.tokens_17, feats)
    return p_l, pl_l


def forward_student_v5_obs(actor_params: dict, obs: ClassicSingleAgentObservation):
    return forward_student_v5(actor_params, extract_looped_batch(obs))


def forward_student_v5_single(actor_params: dict, obs: ClassicSingleAgentObservation):
    feats = jax.tree.map(lambda x: x[None, ...], _extract_looped_single(obs))
    p_l, pl_l = forward_student_v5(actor_params, feats)
    return p_l[0], pl_l[0]


def forward_teacher_v5(
    t_params: dict,
    obs: ClassicSingleAgentObservation,
    feats: LoopedFeatures,
    omni_feat: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    # Pass-phase privilege masking -> zero Pass leakage!
    is_play = (obs.match.phase != PASS).astype(jnp.float32)
    masked_omni = omni_feat * is_play[:, None]

    g_in = jnp.concatenate([feats.global_feat, masked_omni], axis=-1)  # [B, 690]
    omni_17 = build_omni_17_batch(feats.active_cards, masked_omni)  # [B, 17, 6]
    tok_in = jnp.concatenate([feats.tokens_17, omni_17], axis=-1)  # [B, 17, 26]

    p_l, pl_l, x_norm = _forward_looped_backbone(t_params, g_in, tok_in, feats)
    # Pool 'me' token + mean of all 4 player tokens for omniscient value
    p_pool = jnp.mean(x_norm[:, 13:, :], axis=1)
    v_in = jnp.concatenate([x_norm[:, 13, :], p_pool], axis=-1)
    val = _linear(jax.nn.silu(_linear(v_in, t_params["v_fc1"])), t_params["v_out"]).squeeze(-1)
    return p_l, pl_l, val


def make_exportable_v5(actor_params: dict):
    def policy(observation: ClassicSingleAgentObservation):
        p_l, pl_l = forward_student_v5_obs(actor_params, observation)
        return p_l.astype(jnp.float32), pl_l.astype(jnp.float32)

    return policy


# ---------------------------------------------------------------------------
# 3. Environment Pool Supporting External Graphs + v5 Self-Play!
# ---------------------------------------------------------------------------


def make_pool_ops_v5(opp_kind: str, external_sub: heart.Submission | None = None):
    if opp_kind != "self-play-v5":
        return make_batched_pool_ops_v3(opp_kind, external_sub=external_sub)

    core = ClassicEnv()

    def _choose_sp(match: ClassicState, ph: jax.Array, plh: jax.Array, key: jax.Array, opp_act: dict):
        seat = match.active_player.astype(jnp.int32)
        s_obs = _seat_obs(match, seat, ph, plh)
        p_l, pl_l = forward_student_v5_single(opp_act, s_obs)
        p_act = jax.random.categorical(key, jnp.where(s_obs.pass_action_mask, p_l * 3.0, -1e9)).astype(jnp.int32)
        slot_act = jax.random.categorical(key, jnp.where(s_obs.play_action_mask, pl_l * 3.0, -1e9)).astype(jnp.int32)
        return jnp.where(match.phase == PASS, p_act, s_obs.play_hand_cards[slot_act].astype(jnp.int32))

    def _adv(match, ph, plh, l_seat, o_key, opp_act, tot_r, dc, sm):
        def cond(c):
            return (~c[0].terminated) & (c[0].active_player != l_seat)

        def body(c):
            m, p_h, pl_h, k, rw, d_c, s_m = c
            k, ak = jax.random.split(k)
            act = _choose_sp(m, p_h, pl_h, ak, opp_act)
            nm, _, sr, _, info = core.step(m, act)
            nph, nplh = _sync_all_hands(m, nm, p_h, pl_h)
            return (
                nm, nph, nplh, k, rw + sr[l_seat],
                d_c | info.deal_completed, s_m | (info.deal_completed & (info.moon_shooter == l_seat)),
            )

        return jax.lax.while_loop(cond, body, (match, ph, plh, o_key, tot_r, dc, sm))

    def reset_single(key, l_seat, opp_act):
        mk, ok = jax.random.split(key)
        m, _ = core.reset(mk)
        h = _all_seat_slots(m)
        m, ph, plh, ok, _, _, _ = _adv(
            m, h, h, l_seat, ok, opp_act,
            jnp.asarray(0.0, jnp.float32), jnp.asarray(False), jnp.asarray(False),
        )
        return PoolEnvState(m, ph, plh, ok, l_seat), _seat_obs(m, l_seat, ph, plh), _extract_omni_single(m, l_seat)

    def step_single(st: PoolEnvState, act: jax.Array, opp_act: dict, rk: jax.Array):
        seat = st.learner_seat
        safe_s = jnp.clip(act, 0, HAND_SIZE - 1)
        c_act = jnp.where(st.match.phase == PASS, act, st.play_hands[seat][safe_s].astype(jnp.int32))
        nm, _, sr, _, info = core.step(st.match, c_act)
        nph, nplh = _sync_all_hands(st.match, nm, st.pass_hands, st.play_hands)
        nm, nph, nplh, nk, tot_r, dd, sm = _adv(
            nm, nph, nplh, seat, st.opp_key, opp_act,
            sr[seat], info.deal_completed, info.deal_completed & (info.moon_shooter == seat),
        )
        term = nm.terminated
        nst = PoolEnvState(nm, nph, nplh, nk, seat)
        nob = _seat_obs(nm, seat, nph, nplh)
        nom = _extract_omni_single(nm, seat)
        fst, fob, fom = reset_single(rk, seat, opp_act)
        return (
            jax.tree.map(lambda f, n: jnp.where(term, f, n), fst, nst),
            jax.tree.map(lambda f, n: jnp.where(term, f, n), fob, nob),
            jnp.where(term, fom, nom),
            tot_r, dd | term, dd, sm,
        )

    return (
        lambda ks, ss, oa: jax.vmap(lambda k, s: reset_single(k, s, oa))(ks, ss),
        lambda sts, acts, oa, rks: jax.vmap(lambda s, a, r: step_single(s, a, oa, r))(sts, acts, rks),
    )


# ---------------------------------------------------------------------------
# 4. Training Steps (Teacher BC, Gen-2 Teacher PPO, Student Looped OPD+PPO)
# ---------------------------------------------------------------------------


def _masked_dist(logits: jax.Array, mask: jax.Array):
    masked = jnp.where(mask, logits, -1e9)
    logp = jax.nn.log_softmax(masked, axis=-1)
    probs = jnp.where(mask, jnp.exp(logp), 0.0)
    ent = -jnp.sum(probs * jnp.where(mask, logp, 0.0), axis=-1)
    return masked, logp, probs, ent


def save_ckpt(params: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(jax.tree.map(lambda x: np.asarray(jax.device_get(x)), params), f)


def load_ckpt(path: Path) -> dict:
    with path.open("rb") as f:
        return jax.tree.map(jnp.asarray, pickle.load(f))


def make_teacher_bc_v5(env_groups: tuple, bc_steps_roll: int = 28, bc_lr: float = 1e-3):
    hard_pass = make_rule_pass_policy("hard")
    hard_play = make_rule_policy("hard")

    def _exp_act(obs: ClassicSingleAgentObservation, key: jax.Array, use_custom: bool):
        if use_custom:
            p_a = custom_heuristic_pass(obs.match, key)
            c_a = custom_heuristic_play(obs.match, key)
        else:
            p_a = hard_pass(obs.match, key)
            c_a = hard_play(obs.match.game, key)
        s_a = jnp.argmax(obs.play_hand_cards == c_a).astype(jnp.int32)
        return jnp.where(obs.match.phase == PASS, p_a, s_a)

    @jax.jit
    def bc_iter(t_params, opt_state, dummy_opp, g_st, g_ob, g_om, rng_key):
        def collect(carry, _):
            st_t, ob_t, om_t, key = carry
            key, tk, rk = jax.random.split(key, 3)
            obs_l, om_l, act_l, pass_l, nst, nob, nom = [], [], [], [], [], [], []
            for idx, ((_, step_fn), st, ob, om) in enumerate(zip(env_groups, st_t, ob_t, om_t)):
                n_e = ob.play_hand_cards.shape[0]
                tks = jax.random.split(jax.random.fold_in(tk, idx), n_e)
                rks = jax.random.split(jax.random.fold_in(rk, idx), n_e)
                acts = jax.vmap(lambda o, k: _exp_act(o, k, (idx % 2) == 1))(ob, tks)
                ns, no, no_m, _, _, _, _ = step_fn(st, acts, dummy_opp, rks)
                nst.append(ns); nob.append(no); nom.append(no_m)
                obs_l.append(ob); om_l.append(om); act_l.append(acts); pass_l.append(ob.match.phase == PASS)
            return (tuple(nst), tuple(nob), tuple(nom), key), (
                jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *obs_l),
                jnp.concatenate(om_l, axis=0),
                jnp.concatenate(act_l, axis=0),
                jnp.concatenate(pass_l, axis=0),
            )

        (g_st, g_ob, g_om, rng_key), (all_o, all_om, all_a, all_p) = jax.lax.scan(
            collect, (g_st, g_ob, g_om, rng_key), None, length=bc_steps_roll
        )
        n_tot = all_a.size
        f_o = jax.tree.map(lambda x: x.reshape((n_tot, *x.shape[2:])), all_o)
        f_om = all_om.reshape((n_tot, all_om.shape[-1]))
        f_a = all_a.reshape((n_tot,))
        f_p = all_p.reshape((n_tot,))
        num_mb = 8
        mb_sz = n_tot // num_mb

        def ep_fn(carry, _):
            p, opt, key = carry
            key, pk = jax.random.split(key)
            idxs_all = jax.random.permutation(pk, n_tot).reshape((num_mb, mb_sz))

            def mb_fn(inner, idxs):
                w, o_s = inner
                mb_o = jax.tree.map(lambda x: x[idxs], f_o)
                mb_om, mb_a, mb_p = f_om[idxs], f_a[idxs], f_p[idxs]
                mb_f = extract_looped_batch(mb_o)

                def ce(weights):
                    p_l, pl_l, _ = forward_teacher_v5(weights, mb_o, mb_f, mb_om)
                    p_lp = jax.nn.log_softmax(jnp.where(mb_o.pass_action_mask, p_l, -1e9), axis=-1)
                    pl_lp = jax.nn.log_softmax(jnp.where(mb_o.play_action_mask, pl_l, -1e9), axis=-1)
                    spl = jnp.clip(mb_a, 0, HAND_SIZE - 1)
                    nll = jnp.where(
                        mb_p,
                        -jnp.take_along_axis(p_lp, mb_a[:, None], axis=-1).squeeze(-1),
                        -jnp.take_along_axis(pl_lp, spl[:, None], axis=-1).squeeze(-1),
                    )
                    acc = jnp.mean(
                        jnp.where(
                            mb_p,
                            jnp.argmax(jnp.where(mb_o.pass_action_mask, p_l, -1e9), axis=-1) == mb_a,
                            jnp.argmax(jnp.where(mb_o.play_action_mask, pl_l, -1e9), axis=-1) == spl,
                        )
                    )
                    return jnp.mean(nll), acc

                (loss, acc), grads = jax.value_and_grad(ce, has_aux=True)(w)
                w, o_s = adam_update(w, grads, o_s, lr=bc_lr)
                return (w, o_s), (loss, acc)

            (p, opt), (ls, acs) = jax.lax.scan(mb_fn, (p, opt), idxs_all)
            return (p, opt, key), (jnp.mean(ls), jnp.mean(acs))

        (t_params, opt_state, rng_key), (ls, acs) = jax.lax.scan(
            ep_fn, (t_params, opt_state, rng_key), None, length=2
        )
        return t_params, opt_state, g_st, g_ob, g_om, rng_key, jnp.mean(ls), jnp.mean(acs)

    return bc_iter


class TeacherTr(NamedTuple):
    obs: ClassicSingleAgentObservation
    omni: jax.Array
    action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    reward: jax.Array
    done: jax.Array
    is_pass: jax.Array


def make_teacher_ppo_v5(env_groups: tuple, group_sizes: tuple[int, ...], rollout_steps: int = 56):
    total_envs = sum(group_sizes)
    batch_size = total_envs * rollout_steps
    num_mb = 8
    mb_sz = batch_size // num_mb
    offsets, cur = [], 0
    for sz in group_sizes:
        offsets.append((cur, cur + sz)); cur += sz

    @jax.jit
    def t_iter(t_params, opt_state, dummy_opp, g_st, g_ob, g_om, rng_key, curr_lr):
        def roll(carry, _):
            st_t, ob_t, om_t, key = carry
            key, ak, rk = jax.random.split(key, 3)
            f_obs = jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *ob_t)
            f_om = jnp.concatenate(om_t, axis=0)
            feats = extract_looped_batch(f_obs)

            p_l, pl_l, vals = forward_teacher_v5(t_params, f_obs, feats, f_om)
            is_p = f_obs.match.phase == PASS
            mp, p_lp, _, _ = _masked_dist(p_l, f_obs.pass_action_mask)
            mpl, pl_lp, _, _ = _masked_dist(pl_l, f_obs.play_action_mask)
            pa = jax.random.categorical(ak, mp, axis=-1)
            pla = jax.random.categorical(ak, mpl, axis=-1)
            acts = jnp.where(is_p, pa, pla).astype(jnp.int32)
            lps = jnp.where(
                is_p,
                jnp.take_along_axis(p_lp, pa[:, None], axis=-1).squeeze(-1),
                jnp.take_along_axis(pl_lp, pla[:, None], axis=-1).squeeze(-1),
            )

            nst, nob, nom, rwl, dnl, dll, mnl = [], [], [], [], [], [], []
            for gi, ((_, s_fn), st, (lo, hi)) in enumerate(zip(env_groups, st_t, offsets)):
                rks = jax.random.split(jax.random.fold_in(rk, gi), hi - lo)
                ns, no, no_m, rw, dn, dl, sm = s_fn(st, acts[lo:hi], dummy_opp, rks)
                nst.append(ns); nob.append(no); nom.append(no_m)
                rwl.append(rw); dnl.append(dn); dll.append(dl); mnl.append(sm)

            raw_r = jnp.concatenate(rwl, axis=0)
            tr = TeacherTr(f_obs, f_om, acts, lps, vals, raw_r / 26.0, jnp.concatenate(dnl, axis=0), is_p)
            return (tuple(nst), tuple(nob), tuple(nom), key), (tr, raw_r, jnp.concatenate(dll, axis=0), jnp.concatenate(mnl, axis=0))

        (g_st, g_ob, g_om, rng_key), (traj, raw_r, deals, moons) = jax.lax.scan(
            roll, (g_st, g_ob, g_om, rng_key), None, length=rollout_steps
        )
        fl_o = jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *g_ob)
        fl_om = jnp.concatenate(g_om, axis=0)
        _, _, last_v = forward_teacher_v5(t_params, fl_o, extract_looped_batch(fl_o), fl_om)

        def gae_fn(carry, tr: TeacherTr):
            gae, nv = carry
            nd = 1.0 - tr.done.astype(jnp.float32)
            d = tr.reward + nv * nd - tr.value
            gae = d + 0.95 * nd * gae
            return (gae, tr.value), (gae, gae + tr.value)

        _, (advs, rets) = jax.lax.scan(gae_fn, (jnp.zeros_like(last_v), last_v), traj, reverse=True)
        f_tr = jax.tree.map(lambda x: x.reshape((batch_size, *x.shape[2:])), traj)
        f_adv, f_ret = advs.reshape((batch_size,)), rets.reshape((batch_size,))

        def ep_fn(carry, _):
            p, opt, key, stopped = carry
            key, pk = jax.random.split(key)
            mbs = jax.random.permutation(pk, batch_size).reshape((num_mb, mb_sz))

            def run_e(_):
                def mb_fn(inner, idxs):
                    w, o_s = inner
                    mt = jax.tree.map(lambda x: x[idxs], f_tr)
                    ma = (f_adv[idxs] - jnp.mean(f_adv[idxs])) / (jnp.std(f_adv[idxs]) + 1e-8)
                    mr = f_ret[idxs]
                    mf = extract_looped_batch(mt.obs)

                    def l_fn(weights):
                        pl_p, pl_c, vp = forward_teacher_v5(weights, mt.obs, mf, mt.omni)
                        _, p_lp, _, p_ent = _masked_dist(pl_p, mt.obs.pass_action_mask)
                        _, c_lp, _, c_ent = _masked_dist(pl_c, mt.obs.play_action_mask)
                        spl = jnp.clip(mt.action, 0, HAND_SIZE - 1)
                        nlp = jnp.where(
                            mt.is_pass,
                            jnp.take_along_axis(p_lp, mt.action[:, None], axis=-1).squeeze(-1),
                            jnp.take_along_axis(c_lp, spl[:, None], axis=-1).squeeze(-1),
                        )
                        lr_ = nlp - mt.log_prob
                        rat = jnp.exp(lr_)
                        akl = jnp.mean((rat - 1.0) - lr_)
                        pg = -jnp.mean(jnp.minimum(rat * ma, jnp.clip(rat, 0.8, 1.2) * ma))
                        vc = mt.value + jnp.clip(vp - mt.value, -0.2, 0.2)
                        vf = 0.5 * jnp.mean(jnp.maximum(jnp.square(vp - mr), jnp.square(vc - mr)))
                        ent = jnp.mean(jnp.where(mt.is_pass, 0.005 * p_ent, 0.01 * c_ent))
                        return pg + 0.5 * vf - ent, (vf, akl)

                    (_, (vfl, klv)), grads = jax.value_and_grad(l_fn, has_aux=True)(w)
                    w, o_s = adam_update(w, grads, o_s, lr=curr_lr)
                    return (w, o_s), (vfl, klv)

                (po, oo), (vfs, kls) = jax.lax.scan(mb_fn, (p, opt), mbs)
                return po, oo, jnp.mean(kls) > 0.025, (jnp.mean(vfs), jnp.mean(kls))

            def skip_e(_):
                z = jnp.asarray(0.0, jnp.float32)
                return p, opt, jnp.asarray(True), (z, z)

            po, oo, ns, m = jax.lax.cond(stopped, skip_e, run_e, operand=None)
            return (po, oo, key, ns), m

        (t_params, opt_state, rng_key, _), m = jax.lax.scan(
            ep_fn, (t_params, opt_state, rng_key, jnp.asarray(False)), None, length=4
        )
        lo0, hi0 = offsets[0]
        g0_p = -jnp.sum(raw_r[:, lo0:hi0]) / jnp.maximum(jnp.sum(deals[:, lo0:hi0]), 1)
        all_p = -jnp.sum(raw_r) / jnp.maximum(jnp.sum(deals), 1)
        mr = jnp.sum(moons) / jnp.maximum(jnp.sum(deals), 1)
        return t_params, opt_state, g_st, g_ob, g_om, rng_key, (g0_p, all_p, mr, jnp.mean(m[0]), jnp.mean(m[1]))

    return t_iter


class StudentTr(NamedTuple):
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


def make_student_opd_v5(
    env_groups: tuple, group_sizes: tuple[int, ...], rollout_steps: int = 56, teacher_temp: float = 1.5
):
    total_envs = sum(group_sizes)
    batch_size = total_envs * rollout_steps
    num_mb = 8
    mb_sz = batch_size // num_mb
    offsets, cur = [], 0
    for sz in group_sizes:
        offsets.append((cur, cur + sz)); cur += sz

    @jax.jit
    def s_iter(s_params, opt_state, t_params, opp_actor, g_st, g_ob, g_om, rng_key, curr_lr, opd_w, ppo_w):
        def roll(carry, _):
            st_t, ob_t, om_t, key = carry
            key, ak, rk = jax.random.split(key, 3)
            f_obs = jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *ob_t)
            f_om = jnp.concatenate(om_t, axis=0)
            feats = extract_looped_batch(f_obs)

            p_l, pl_l = forward_student_v5(s_params["actor"], feats)
            vu, vl, vo = forward_critic(s_params["critic"], feats.global_feat, f_om, "dual")

            is_p = f_obs.match.phase == PASS
            mp, p_lp, _, _ = _masked_dist(p_l, f_obs.pass_action_mask)
            mpl, pl_lp, _, pl_ent = _masked_dist(pl_l, f_obs.play_action_mask)
            pa = jax.random.categorical(ak, mp, axis=-1)
            pla = jax.random.categorical(ak, mpl, axis=-1)
            acts = jnp.where(is_p, pa, pla).astype(jnp.int32)
            lps = jnp.where(
                is_p,
                jnp.take_along_axis(p_lp, pa[:, None], axis=-1).squeeze(-1),
                jnp.take_along_axis(pl_lp, pla[:, None], axis=-1).squeeze(-1),
            )

            nst, nob, nom, rwl, dnl, dll, mnl = [], [], [], [], [], [], []
            for gi, ((_, s_fn), st, (lo, hi)) in enumerate(zip(env_groups, st_t, offsets)):
                rks = jax.random.split(jax.random.fold_in(rk, gi), hi - lo)
                ns, no, no_m, rw, dn, dl, sm = s_fn(st, acts[lo:hi], opp_actor, rks)
                nst.append(ns); nob.append(no); nom.append(no_m)
                rwl.append(rw); dnl.append(dn); dll.append(dl); mnl.append(sm)

            raw_r = jnp.concatenate(rwl, axis=0)
            tr = StudentTr(f_obs, f_om, acts, lps, vu, vl, vo, raw_r / 26.0, jnp.concatenate(dnl, axis=0), is_p)
            return (tuple(nst), tuple(nob), tuple(nom), key), (
                tr, raw_r, jnp.concatenate(dll, axis=0), jnp.concatenate(mnl, axis=0), pl_ent
            )

        (g_st, g_ob, g_om, rng_key), (traj, raw_r, deals, moons, r_ent) = jax.lax.scan(
            roll, (g_st, g_ob, g_om, rng_key), None, length=rollout_steps
        )
        pm_f = (~traj.is_pass).astype(jnp.float32)
        ent_mean = jnp.sum(r_ent * pm_f) / jnp.maximum(jnp.sum(pm_f), 1.0)
        eff_ent = jnp.where(ent_mean < 0.3, 0.02, 0.01)

        fl_o = jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *g_ob)
        fl_om = jnp.concatenate(g_om, axis=0)
        last_v, _, _ = forward_critic(s_params["critic"], extract_looped_batch(fl_o).global_feat, fl_om, "dual")

        def gae_fn(carry, tr: StudentTr):
            gae, nv = carry
            nd = 1.0 - tr.done.astype(jnp.float32)
            d = tr.reward + nv * nd - tr.v_used
            gae = d + 0.95 * nd * gae
            return (gae, tr.v_used), (gae, gae + tr.v_used)

        _, (advs, rets) = jax.lax.scan(gae_fn, (jnp.zeros_like(last_v), last_v), traj, reverse=True)
        f_tr = jax.tree.map(lambda x: x.reshape((batch_size, *x.shape[2:])), traj)
        f_adv, f_ret = advs.reshape((batch_size,)), rets.reshape((batch_size,))

        def ep_fn(carry, _):
            p, opt, key, stopped = carry
            key, pk = jax.random.split(key)
            mbs = jax.random.permutation(pk, batch_size).reshape((num_mb, mb_sz))

            def run_e(_):
                def mb_fn(inner, idxs):
                    w, o_s = inner
                    mt = jax.tree.map(lambda x: x[idxs], f_tr)
                    ma, mr = f_adv[idxs], f_ret[idxs]
                    mf = extract_looped_batch(mt.obs)

                    is_p = mt.is_pass.astype(jnp.float32)
                    is_pl = 1.0 - is_p
                    pc, plc = jnp.maximum(jnp.sum(is_p), 1.0), jnp.maximum(jnp.sum(is_pl), 1.0)
                    pm, plm = jnp.sum(ma * is_p) / pc, jnp.sum(ma * is_pl) / plc
                    ps = jnp.sqrt(jnp.sum(jnp.square(ma - pm) * is_p) / pc + 1e-8)
                    pls = jnp.sqrt(jnp.sum(jnp.square(ma - plm) * is_pl) / plc + 1e-8)
                    norm_adv = jnp.where(mt.is_pass, (ma - pm) / ps, (ma - plm) / pls)

                    tp_l, tpl_l, _ = jax.lax.stop_gradient(forward_teacher_v5(t_params, mt.obs, mf, mt.omni))
                    _, tp_lp, tp_p, _ = _masked_dist(tp_l / teacher_temp, mt.obs.pass_action_mask)
                    _, tpl_lp, tpl_p, _ = _masked_dist(tpl_l / teacher_temp, mt.obs.play_action_mask)

                    def l_fn(weights):
                        sp_l, spl_l = forward_student_v5(weights["actor"], mf)
                        _, vlp, vop = forward_critic(weights["critic"], mf.global_feat, mt.omni, "dual")
                        _, sp_lp, _, sp_ent = _masked_dist(sp_l, mt.obs.pass_action_mask)
                        _, spl_lp, _, spl_ent = _masked_dist(spl_l, mt.obs.play_action_mask)

                        # Trick-progressive OPD
                        tw = 0.4 + 0.6 * (mt.obs.match.game.trick_index.astype(jnp.float32) / 12.0)
                        kl_p = jnp.sum(tp_p * jnp.where(mt.obs.pass_action_mask, tp_lp - sp_lp, 0.0), axis=-1)
                        kl_pl = jnp.sum(tpl_p * jnp.where(mt.obs.play_action_mask, tpl_lp - spl_lp, 0.0), axis=-1)
                        opd_loss = jnp.mean(jnp.where(mt.is_pass, 1.5 * kl_p, tw * kl_pl))

                        acc = jnp.mean(
                            jnp.where(
                                mt.is_pass,
                                jnp.argmax(jnp.where(mt.obs.pass_action_mask, tp_l, -1e9), -1)
                                == jnp.argmax(jnp.where(mt.obs.pass_action_mask, sp_l, -1e9), -1),
                                jnp.argmax(jnp.where(mt.obs.play_action_mask, tpl_l, -1e9), -1)
                                == jnp.argmax(jnp.where(mt.obs.play_action_mask, spl_l, -1e9), -1),
                            )
                        )

                        spl_a = jnp.clip(mt.action, 0, HAND_SIZE - 1)
                        nlp = jnp.where(
                            mt.is_pass,
                            jnp.take_along_axis(sp_lp, mt.action[:, None], -1).squeeze(-1),
                            jnp.take_along_axis(spl_lp, spl_a[:, None], -1).squeeze(-1),
                        )
                        lr_ = nlp - mt.log_prob
                        rat = jnp.exp(lr_)
                        akl = jnp.mean((rat - 1.0) - lr_)
                        sw = jnp.where(mt.is_pass, 1.5, 1.0)
                        pg = -jnp.mean(sw * jnp.minimum(rat * norm_adv, jnp.clip(rat, 0.8, 1.2) * norm_adv))

                        vlc = mt.v_local + jnp.clip(vlp - mt.v_local, -0.2, 0.2)
                        vfl = 0.5 * jnp.mean(jnp.maximum(jnp.square(vlp - mr), jnp.square(vlc - mr)))
                        voc = mt.v_omni + jnp.clip(vop - mt.v_omni, -0.2, 0.2)
                        vfo = 0.5 * jnp.mean(jnp.maximum(jnp.square(vop - mr), jnp.square(voc - mr)))
                        ent = jnp.mean(jnp.where(mt.is_pass, 0.005 * sp_ent, eff_ent * spl_ent))

                        return opd_w * opd_loss + ppo_w * (pg - ent) + 0.5 * (vfl + vfo), (opd_loss, acc, vfl + vfo, akl)

                    (_, aux), grads = jax.value_and_grad(l_fn, has_aux=True)(w)
                    w, o_s = adam_update(w, grads, o_s, lr=curr_lr)
                    return (w, o_s), aux

                (po, oo), auxs = jax.lax.scan(mb_fn, (p, opt), mbs)
                ep_kl = jnp.mean(auxs[3])
                return po, oo, (ppo_w > 0.5) & (ep_kl > 0.025), tuple(jnp.mean(a) for a in auxs)

            def skip_e(_):
                z = jnp.asarray(0.0, jnp.float32)
                return p, opt, jnp.asarray(True), (z, z, z, z)

            po, oo, ns, m = jax.lax.cond(stopped, skip_e, run_e, operand=None)
            return (po, oo, key, ns), m

        (s_params, opt_state, rng_key, _), m = jax.lax.scan(
            ep_fn, (s_params, opt_state, rng_key, jnp.asarray(False)), None, length=4
        )
        lo0, hi0 = offsets[0]
        g0_p = -jnp.sum(raw_r[:, lo0:hi0]) / jnp.maximum(jnp.sum(deals[:, lo0:hi0]), 1)
        all_p = -jnp.sum(raw_r) / jnp.maximum(jnp.sum(deals), 1)
        mr = jnp.sum(moons) / jnp.maximum(jnp.sum(deals), 1)
        return s_params, opt_state, g_st, g_ob, g_om, rng_key, (
            g0_p, all_p, mr, ent_mean, jnp.mean(m[0]), jnp.mean(m[1]), jnp.mean(m[2])
        )

    return s_iter


def make_greedy_eval_v5(
    opp_kind: str, is_teacher: bool, external_sub: heart.Submission | None = None,
    num_envs: int = 128, steps: int = 140,
):
    reset_b, step_b = make_pool_ops_v5(opp_kind, external_sub=external_sub)

    @jax.jit
    def evaluate(params, key):
        rks = jax.random.split(key, num_envs)
        seats = jnp.arange(num_envs, dtype=jnp.int32) % NUM_PLAYERS
        st, ob, om = reset_b(rks, seats, params)

        def body(carry, si):
            s_c, o_c, m_c = carry
            feats = extract_looped_batch(o_c)
            if is_teacher:
                pl_p, pl_c, _ = forward_teacher_v5(params, o_c, feats, m_c)
            else:
                pl_p, pl_c = forward_student_v5(params, feats)
            pa = jnp.argmax(jnp.where(o_c.pass_action_mask, pl_p, -1e9), -1).astype(jnp.int32)
            pla = jnp.argmax(jnp.where(o_c.play_action_mask, pl_c, -1e9), -1).astype(jnp.int32)
            acts = jnp.where(o_c.match.phase == PASS, pa, pla)
            rk = jax.random.split(jax.random.fold_in(key, si + 1000), num_envs)
            ns, no, nom, rw, _, dl, sm = step_b(s_c, acts, params, rk)
            return (ns, no, nom), (rw, dl, sm)

        _, (rws, dls, mns) = jax.lax.scan(body, (st, ob, om), jnp.arange(steps))
        return -jnp.sum(rws) / jnp.maximum(jnp.sum(dls), 1), jnp.sum(mns) / jnp.maximum(jnp.sum(dls), 1)

    return evaluate


# ---------------------------------------------------------------------------
# 5. Main CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="HEART v5: 17-Token Looped Transformer + Gen-2 Omni-OPD.")
    parser.add_argument("--dim", type=int, default=48)
    parser.add_argument("--ffn-dim", type=int, default=112)
    parser.add_argument("--num-loops", type=int, default=4)
    parser.add_argument("--teacher-bc-steps", type=int, default=40)
    parser.add_argument("--teacher-iters", type=int, default=800)
    parser.add_argument("--student-iters", type=int, default=3000)
    parser.add_argument("--early-stop-patience", type=int, default=10)
    parser.add_argument("--total-envs", type=int, default=256)
    parser.add_argument("--rollout-steps", type=int, default=56)
    parser.add_argument("--teacher-temp", type=float, default=1.5)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--snapshot-every", type=int, default=50)
    parser.add_argument("--teacher-ckpt", type=str, default="checkpoints/omni_teacher_gen2_looped.pkl")
    parser.add_argument("--skip-teacher-train", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="submissions/my-looped-opd")
    parser.add_argument("--name", type=str, default="looped-mqa-opd-v5")
    parser.add_argument(
        "--description",
        type=str,
        default="17-Token Looped MQA/SwiGLU/Sink Transformer + Gen-2 Omni-OPD + Self-Play League",
    )
    parser.add_argument("--eval-league", action="store_true")
    args = parser.parse_args()

    print(
        f"[HEART v5 Looped-OPD] Devices: {jax.devices()} | dim={args.dim}, ffn={args.ffn_dim}, loops={args.num_loops}"
    )
    key = jax.random.key(args.seed)
    key, tk, sk, rk1, rk2 = jax.random.split(key, 5)

    t_params = init_teacher_v5(tk, dim=80, ffn_dim=160, num_loops=4)
    s_params = init_student_v5(sk, dim=args.dim, ffn_dim=args.ffn_dim, num_loops=args.num_loops)
    print(
        f"[HEART v5 Looped-OPD] Gen-2 Teacher Params: {sum(x.size for x in jax.tree.leaves(t_params)):,} | "
        f"Looped Student Actor Params: {sum(x.size for x in jax.tree.leaves(s_params['actor'])):,}"
    )

    # Load strong external RL opponents (including our own 6.040 champion my-opd-long!)
    def _load_opt(name: str):
        p = Path("submissions") / name / "entry.bin"
        return heart.load_submission(p.read_bytes(), name) if p.exists() else None

    hj_sub = _load_opt("hyunwoo-jung")
    opd_sub = _load_opt("my-opd-long") or _load_opt("my-opd-v2")
    zye_sub = _load_opt("calmdown-zye")

    unit = args.total_envs // 8
    # Teacher Pool: 37.5% HJ, 25% my-opd-long, 12.5% ZYE, 12.5% rule-hard, 12.5% custom
    t_specs = [
        ("hyunwoo-jung", make_pool_ops_v5("external", hj_sub), unit * 3)
        if hj_sub else ("rule-hard-1", make_pool_ops_v5("rule-hard"), unit * 3),
        ("my-opd-long", make_pool_ops_v5("external", opd_sub), unit * 2)
        if opd_sub else ("rule-hard-2", make_pool_ops_v5("rule-hard"), unit * 2),
        ("calmdown-zye", make_pool_ops_v5("external", zye_sub), unit)
        if zye_sub else ("rule-medium", make_pool_ops_v5("rule-medium"), unit),
        ("rule-hard", make_pool_ops_v5("rule-hard"), unit),
        ("custom-heuristic", make_pool_ops_v5("custom-heuristic"), args.total_envs - unit * 7),
    ]
    # Student Pool: replaces custom-heuristic + 1 unit of opd-long with LIVE v5 Self-Play Ring Buffer!
    s_specs = [
        t_specs[0],  # 37.5% hyunwoo-jung
        ("my-opd-long", make_pool_ops_v5("external", opd_sub), unit)
        if opd_sub else ("rule-hard-2", make_pool_ops_v5("rule-hard"), unit),  # 12.5% opd-long
        t_specs[2],  # 12.5% calmdown-zye
        t_specs[3],  # 12.5% rule-hard
        ("self-play-v5", make_pool_ops_v5("self-play-v5"), args.total_envs - unit * 6),  # 25% Live Self-Play!
    ]

    def _reset_pool(specs_list, rkey, opp_act):
        stl, obl, oml = [], [], []
        for idx, (_, (r_fn, _), sz) in enumerate(specs_list):
            rks = jax.random.split(jax.random.fold_in(rkey, idx), sz)
            seats = jnp.arange(sz, dtype=jnp.int32) % NUM_PLAYERS
            st, ob, om = r_fn(rks, seats, opp_act)
            stl.append(st); obl.append(ob); oml.append(om)
        return tuple(stl), tuple(obl), tuple(oml)

    ckpt_path = Path(args.teacher_ckpt)
    start_time = time.perf_counter()

    # ==================================================================
    # STAGE 1: Gen-2 Omniscient Looped Super-Teacher
    # ==================================================================
    if args.skip_teacher_train and ckpt_path.exists():
        print(f"\n[Stage 1: Skipped] Loading Gen-2 Super-Teacher from {ckpt_path}...")
        frozen_teacher = load_ckpt(ckpt_path)
    else:
        t_names = tuple(s[0] for s in t_specs)
        t_ops = tuple(s[1] for s in t_specs)
        t_sizes = tuple(s[2] for s in t_specs)
        g_st, g_ob, g_om = _reset_pool(t_specs, rk1, s_params["actor"])

        if args.teacher_bc_steps > 0:
            print(f"\n[Stage 1a: Gen-2 Teacher BC] {args.teacher_bc_steps} steps...")
            t_bc_opt = adam_init(t_params)
            t_bc_fn = make_teacher_bc_v5(t_ops)
            for si in range(1, args.teacher_bc_steps + 1):
                t_params, t_bc_opt, g_st, g_ob, g_om, key, bl, ba = t_bc_fn(
                    t_params, t_bc_opt, s_params["actor"], g_st, g_ob, g_om, key
                )
                if si == 1 or si % 10 == 0 or si == args.teacher_bc_steps:
                    print(f"  [Teacher BC] {si:3d}/{args.teacher_bc_steps} | CE: {float(bl):.4f} | Acc: {float(ba)*100:5.1f}% | Time: {time.perf_counter()-start_time:5.1f}s")

        print(f"\n[Stage 1b: Gen-2 Super-Teacher PPO] {args.teacher_iters} iters | Pool: {dict(zip(t_names, t_sizes))}")
        t_opt = adam_init(t_params)
        t_step = make_teacher_ppo_v5(t_ops, t_sizes, rollout_steps=args.rollout_steps)
        te_hj = make_greedy_eval_v5("external", True, hj_sub) if hj_sub else make_greedy_eval_v5("rule-hard", True)
        te_hd = make_greedy_eval_v5("rule-hard", True)

        best_ts = float("inf")
        best_tp = jax.tree.map(jnp.array, t_params)
        for it in range(1, args.teacher_iters + 1):
            prog = it / max(1, args.teacher_iters)
            lr = jnp.asarray(5e-4 * (0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * prog))), jnp.float32)
            t_params, t_opt, g_st, g_ob, g_om, key, tm = t_step(
                t_params, t_opt, s_params["actor"], g_st, g_ob, g_om, key, lr
            )
            g0p, allp, mr, vfl, klv = (float(x) for x in tm)
            if it == 1 or it % 25 == 0 or it == args.teacher_iters:
                print(f"  [Gen2-T] Iter {it:4d}/{args.teacher_iters} | vsHJ: {g0p:5.2f} | Pool: {allp:5.2f} | VF: {vfl:.4f} | KL: {klv:.4f} | Moon: {mr*100:4.2f}% | Time: {time.perf_counter()-start_time:6.1f}s")
            if it % args.eval_every == 0 or it == args.teacher_iters:
                hjp, hjm = te_hj(t_params, jax.random.key(777))
                hdp, hdm = te_hd(t_params, jax.random.key(777))
                sc = 0.75 * float(hjp) + 0.25 * float(hdp)
                mk = ""
                if sc < best_ts:
                    best_ts = sc; best_tp = jax.tree.map(jnp.array, t_params); mk = " *BEST TEACHER*"
                print(f"    --> [Gen2 Teacher @ {it}] vsHJ: {float(hjp):5.3f} (M {float(hjm)*100:4.2f}%) | vsHard: {float(hdp):5.3f} | Score: {sc:5.3f}{mk}")

        frozen_teacher = best_tp
        save_ckpt(frozen_teacher, ckpt_path)
        print(f"\n[Gen-2 Teacher Saved] {ckpt_path} (Best Score: {best_ts:.3f})")

    # ==================================================================
    # STAGE 2: Looped Student 3-Phase OPD -> PPO + Live Self-Play
    # ==================================================================
    s_names = tuple(s[0] for s in s_specs)
    s_ops = tuple(s[1] for s in s_specs)
    s_sizes = tuple(s[2] for s in s_specs)
    print(f"\n[Stage 2: Looped Student OPD -> PPO + Self-Play] {args.student_iters} iters | Pool: {dict(zip(s_names, s_sizes))}")

    g_st, g_ob, g_om = _reset_pool(s_specs, rk2, s_params["actor"])
    s_opt = adam_init(s_params)
    s_step = make_student_opd_v5(s_ops, s_sizes, rollout_steps=args.rollout_steps, teacher_temp=args.teacher_temp)

    se_hj = make_greedy_eval_v5("external", False, hj_sub) if hj_sub else make_greedy_eval_v5("rule-hard", False)
    se_opd = make_greedy_eval_v5("external", False, opd_sub) if opd_sub else make_greedy_eval_v5("rule-hard", False)
    se_hd = make_greedy_eval_v5("rule-hard", False)

    sp_ring: list[dict] = [jax.tree.map(jnp.array, s_params["actor"])]
    best_ss = float("inf")
    best_sa = jax.tree.map(jnp.array, s_params["actor"])
    no_imp = 0

    for it in range(1, args.student_iters + 1):
        prog = it / max(1, args.student_iters)
        lr = jnp.asarray(4e-4 * (0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * prog))), jnp.float32)
        opp_act = sp_ring[(it - 1) % len(sp_ring)]

        if prog <= 0.18:
            ptag, opd_w, ppo_w = "[P1:OPD]", 1.5, 0.0
        elif prog <= 0.60:
            ptag = "[P2:HYB]"
            p2 = (prog - 0.18) / 0.42
            opd_w = 1.5 * 0.5 * (1.0 + np.cos(np.pi * p2))
            ppo_w = 0.25 + 0.75 * p2
        else:
            ptag, opd_w, ppo_w = "[P3:PPO]", 0.0, 1.0

        s_params, s_opt, g_st, g_ob, g_om, key, sm = s_step(
            s_params, s_opt, frozen_teacher, opp_act, g_st, g_ob, g_om, key, lr,
            jnp.asarray(opd_w, jnp.float32), jnp.asarray(ppo_w, jnp.float32),
        )
        g0p, allp, mr, pent, okl, tacc, vfl = (float(x) for x in sm)

        if args.snapshot_every > 0 and it % args.snapshot_every == 0:
            sp_ring.append(jax.tree.map(jnp.array, s_params["actor"]))
            if len(sp_ring) > 6:
                sp_ring.pop(0)

        if it == 1 or it % 25 == 0 or it == args.student_iters:
            print(
                f"  [Looped-S] Iter {it:4d}/{args.student_iters} {ptag} | "
                f"vsHJ: {g0p:5.2f} | Pool: {allp:5.2f} | OPD: {okl:.3f} | TAcc: {tacc*100:4.1f}% | "
                f"Ent: {pent:.2f} | VF: {vfl:.3f} | Time: {time.perf_counter()-start_time:6.1f}s"
            )
        if it % args.eval_every == 0 or it == args.student_iters:
            hjp, hjm = se_hj(s_params["actor"], jax.random.key(999))
            opdp, _ = se_opd(s_params["actor"], jax.random.key(888))
            hdp, hdm = se_hd(s_params["actor"], jax.random.key(777))
            # League-aligned composite score: 50% vs HJ + 35% vs OPD-Long + 15% vs Hard!
            sc = 0.50 * float(hjp) + 0.35 * float(opdp) + 0.15 * float(hdp)
            mk = ""
            if sc < best_ss - 0.02:
                best_ss = sc; best_sa = jax.tree.map(jnp.array, s_params["actor"]); no_imp = 0; mk = " *BEST*"
            elif sc < best_ss:
                best_ss = sc; best_sa = jax.tree.map(jnp.array, s_params["actor"]); mk = " *best*"
                if prog > 0.60: no_imp += 1
            else:
                if prog > 0.60: no_imp += 1
            print(
                f"    --> [Eval @ {it}] vsHJ: {float(hjp):5.3f} | vsOPD: {float(opdp):5.3f} | "
                f"vsHard: {float(hdp):5.3f} (M {float(hdm)*100:4.2f}%) | Score: {sc:5.3f}{mk}"
                + (f" [no_imp={no_imp}/{args.early_stop_patience}]" if prog > 0.60 and args.early_stop_patience > 0 else "")
            )
            if args.early_stop_patience > 0 and prog > 0.60 and no_imp >= args.early_stop_patience:
                print(f"\n[Early Stopping] Iter {it} (Best Score: {best_ss:.3f})")
                break

    # ==================================================================
    # STAGE 3: Export & Official League Evaluation
    # ==================================================================
    out_path = Path(args.output_dir)
    entry = heart.save_submission(
        make_exportable_v5(best_sa),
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
        for sub_name in ("hyunwoo-jung", "my-opd-long", "my-opd-v2", "calmdown-zye", "my-v2-large"):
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
