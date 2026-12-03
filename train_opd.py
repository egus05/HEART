"""HEART (classic-v0) Refined Omniscient Teacher -> 3-Phase Hybrid OPD + PPO.

Implements all 5 refined privileged-distillation pillars:
  1. Pass-Phase Leakage Blocking:
     Masks all omniscient features (`omni_global`, `omni_slot`) to 0 during
     `phase == PASS`, so the Teacher learns partial-observation optimal passing
     (100% distillable) and full-omniscient superhuman card play.
  2. Per-Slot Omniscient Teacher Features (13 x 6 extra dims):
     For each card in hand, tells the Teacher exact per-opponent (`left, across, right`)
     counts of strictly higher same-suit cards and exact 100%-certain suit voids.
  3. Soft-Temperature Forward KL (`temp = 1.5`) On-Policy Distillation:
     Student rolls out ON-POLICY; Teacher provides softened target distributions
     so the Student absorbs both top-1 tactics and safe runner-up alternatives.
  4. 3-Phase Transition Schedule:
     - Phase 1 (0%  - 20%): Pure OPD (`opd=1.5`, `ppo=0.0`) + Dual Critic warmup
     - Phase 2 (20% - 65%): Hybrid transition (`opd: 1.5 -> 0.0`, `ppo: 0.2 -> 1.0`)
     - Phase 3 (65% - 100%): Pure Dual-Critic PPO (`opd=0.0`, `ppo=1.0`) to refine
       information-gathering (probing) and uncertainty-safe play!
  5. Reusable Teacher Checkpoints (`--teacher-ckpt`, `--skip-teacher-train`):
     Saves the best Omniscient Teacher to disk so Student ablations can reuse it.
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
from heart.cards import CARD_RANKS, CARD_SUITS, HAND_SIZE, NUM_CARDS, NUM_PLAYERS
from heart.classic import PASS, PASS_COMBINATIONS
from heart.classic_single_agent import ClassicSingleAgentObservation
from train_v2 import (
    ExtractedFeatures,
    _init_attn_block,
    _init_linear,
    _init_ln,
    _layer_norm,
    _linear,
    _self_attention_block,
    adam_init,
    adam_update,
    custom_heuristic_pass,
    custom_heuristic_play,
    extract_features_batch,
    forward_actor_from_features,
    forward_critic,
    init_params,
    make_custom_heuristic_submission,
    make_exportable_policy,
    make_rule_submission,
)
from train_v3 import make_batched_pool_ops_v3


# ---------------------------------------------------------------------------
# 1. Omniscient Per-Slot Features & Teacher Network (Training-Only)
# ---------------------------------------------------------------------------


def _build_omni_slot_features_single(
    play_hand_cards: jax.Array, omni_feat: jax.Array
) -> jax.Array:
    """Compute 6 exact per-slot omniscient features for the Teacher (13, 6).

    omni_feat[:156] holds relative opponents' [left, across, right] 52-card hands.
    """
    opp_hands = omni_feat[: 3 * NUM_CARDS].reshape((3, NUM_CARDS))  # (3, 52)
    safe_c = jnp.clip(play_hand_cards.astype(jnp.int32), 0, NUM_CARDS - 1)
    suits = CARD_SUITS[safe_c]  # (13,)
    ranks = CARD_RANKS[safe_c]  # (13,)

    # Same-suit matrix (13, 52) and strictly higher same-suit matrix (13, 52)
    same_suit = (CARD_SUITS[None, :] == suits[:, None]).astype(jnp.float32)
    higher_same = (
        (CARD_SUITS[None, :] == suits[:, None]) & (CARD_RANKS[None, :] > ranks[:, None])
    ).astype(jnp.float32)

    # opp_hands: (3, 52) -> matmul gives (13, 3) counts per opponent!
    opp_suit_cnts = same_suit @ opp_hands.T  # (13, 3)
    opp_higher_cnts = (higher_same @ opp_hands.T) / 13.0  # (13, 3)
    opp_true_void = (opp_suit_cnts < 0.5).astype(jnp.float32)  # (13, 3)

    valid = (play_hand_cards >= 0).astype(jnp.float32)[:, None]
    return jnp.concatenate([opp_higher_cnts, opp_true_void], axis=-1) * valid  # (13, 6)


build_omni_slot_batch = jax.vmap(_build_omni_slot_features_single)


def init_omni_teacher(
    key: jax.Array, hidden_dim: int = 384, trunk_dim: int = 256, slot_dim: int = 64
) -> dict:
    """Omniscient Teacher Actor-Critic (never exported -> 0 FLOPs constraint)."""
    ks = jax.random.split(key, 20)
    d_in = 378 + 312  # 690
    d_play_slot = 18 + 6  # 24 (private 18 + omniscient 6)
    d_pass_slot = 18  # Pass phase strictly sees private features only!
    d_combo = 4

    return {
        "g_fc1": _init_linear(ks[0], d_in, hidden_dim, scale=jnp.sqrt(2.0)),
        "g_ln1": _init_ln(hidden_dim),
        "g_fc2": _init_linear(ks[1], hidden_dim, trunk_dim, scale=jnp.sqrt(2.0)),
        "g_ln2": _init_ln(trunk_dim),
        "v_fc1": _init_linear(ks[2], trunk_dim, 256, scale=jnp.sqrt(2.0)),
        "v_out": _init_linear(ks[3], 256, 1, scale=0.1),
        # 2-Layer Slot Self-Attention Play Head (with 24-dim omniscient slot inputs)
        "play_ctx": _init_linear(ks[4], trunk_dim, slot_dim, scale=jnp.sqrt(2.0)),
        "play_slot_in": _init_linear(ks[5], d_play_slot, slot_dim, scale=jnp.sqrt(2.0)),
        "play_attn_0": _init_attn_block(ks[6], slot_dim),
        "play_attn_1": _init_attn_block(ks[7], slot_dim),
        "play_out1": _init_linear(ks[8], slot_dim * 2, slot_dim, scale=jnp.sqrt(2.0)),
        "play_out2": _init_linear(ks[9], slot_dim, 1, scale=0.01),
        # 2-Layer Slot Self-Attention Pass Head (private-only to prevent Pass leakage!)
        "pass_ctx": _init_linear(ks[10], trunk_dim, slot_dim, scale=jnp.sqrt(2.0)),
        "pass_slot_in": _init_linear(ks[11], d_pass_slot, slot_dim, scale=jnp.sqrt(2.0)),
        "pass_attn_0": _init_attn_block(ks[12], slot_dim),
        "pass_attn_1": _init_attn_block(ks[13], slot_dim),
        "pass_slot_emb": _init_linear(ks[14], slot_dim, 24, scale=jnp.sqrt(2.0)),
        "pass_slot_score": _init_linear(ks[15], 24, 1, scale=0.05),
        "pass_combo_w": _init_linear(ks[16], 24 + d_combo, 1, scale=0.05),
    }


def forward_omni_teacher(
    t_params: dict,
    obs: ClassicSingleAgentObservation,
    feats: ExtractedFeatures,
    omni_feat: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Forward pass with Pass-Phase Privilege Masking (pillar #1) & Omni Slots (pillar #2)."""
    is_play = (obs.match.phase != PASS).astype(jnp.float32)  # [B]
    # Mask omniscient features to 0 during PASS phase -> zero Pass leakage!
    masked_omni = omni_feat * is_play[:, None]  # [B, 312]

    g_in = jnp.concatenate([feats.global_feat, masked_omni], axis=-1)  # [B, 690]
    g = jax.nn.silu(_layer_norm(_linear(g_in, t_params["g_fc1"]), t_params["g_ln1"]))
    g = jax.nn.silu(_layer_norm(_linear(g, t_params["g_fc2"]), t_params["g_ln2"]))

    v_h = jax.nn.silu(_linear(g, t_params["v_fc1"]))
    value = _linear(v_h, t_params["v_out"]).squeeze(-1)

    # Play Head with 18 private + 6 omniscient slot features
    omni_slots = build_omni_slot_batch(obs.play_hand_cards, masked_omni)  # [B, 13, 6]
    play_slot_in = jnp.concatenate([feats.play_slot_feat, omni_slots], axis=-1)  # [B, 13, 24]

    play_ctx = _linear(g, t_params["play_ctx"])[:, None, :]
    play_s = jax.nn.silu(_linear(play_slot_in, t_params["play_slot_in"]) + play_ctx)
    play_s = _self_attention_block(play_s, feats.play_slot_valid, t_params["play_attn_0"], num_heads=4)
    play_s = _self_attention_block(play_s, feats.play_slot_valid, t_params["play_attn_1"], num_heads=4)
    valid_f = feats.play_slot_valid.astype(jnp.float32)[:, :, None]
    hand_summary = jnp.sum(play_s * valid_f, axis=1, keepdims=True) / jnp.maximum(
        jnp.sum(valid_f, axis=1, keepdims=True), 1.0
    )
    play_h = jax.nn.silu(
        _linear(
            jnp.concatenate([play_s, jnp.broadcast_to(hand_summary, play_s.shape)], axis=-1),
            t_params["play_out1"],
        )
    )
    play_logits = _linear(play_h, t_params["play_out2"]).squeeze(-1)

    # Pass Head (sees masked_omni == 0 during PASS -> 100% private optimal passing!)
    pass_ctx = _linear(g, t_params["pass_ctx"])[:, None, :]
    pass_s = jax.nn.silu(_linear(feats.pass_slot_feat, t_params["pass_slot_in"]) + pass_ctx)
    all_valid = jnp.ones_like(feats.play_slot_valid)
    pass_s = _self_attention_block(pass_s, all_valid, t_params["pass_attn_0"], num_heads=4)
    pass_s = _self_attention_block(pass_s, all_valid, t_params["pass_attn_1"], num_heads=4)
    pass_emb = jax.nn.silu(_linear(pass_s, t_params["pass_slot_emb"]))
    slot_danger = _linear(pass_emb, t_params["pass_slot_score"]).squeeze(-1)

    combos = PASS_COMBINATIONS.astype(jnp.int32)
    base_triple = jnp.sum(slot_danger[:, combos], axis=-1)
    triple_emb_sum = jnp.sum(pass_emb[:, combos, :], axis=2)
    combo_in = jnp.concatenate([jax.nn.tanh(triple_emb_sum), feats.pass_combo_feat], axis=-1)
    pass_logits = base_triple + _linear(combo_in, t_params["pass_combo_w"]).squeeze(-1)

    return pass_logits, play_logits, value


def _masked_dist(logits: jax.Array, mask: jax.Array):
    masked = jnp.where(mask, logits, -1e9)
    logp = jax.nn.log_softmax(masked, axis=-1)
    probs = jnp.where(mask, jnp.exp(logp), 0.0)
    ent = -jnp.sum(probs * jnp.where(mask, logp, 0.0), axis=-1)
    return masked, logp, probs, ent


def save_checkpoint(params: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np_tree = jax.tree.map(lambda x: np.asarray(jax.device_get(x)), params)
    with path.open("wb") as f:
        pickle.dump(np_tree, f)


def load_checkpoint(path: Path) -> dict:
    with path.open("rb") as f:
        np_tree = pickle.load(f)
    return jax.tree.map(jnp.asarray, np_tree)


# ---------------------------------------------------------------------------
# 2. Stage 1a: Teacher BC Warm-Start (Eliminates Slow Random Start!)
# ---------------------------------------------------------------------------


def make_teacher_bc_step(env_groups: tuple, bc_rollout_steps: int = 28, bc_lr: float = 1e-3):
    """Warm-start the Omniscient Teacher with rule-hard + custom-heuristic experts."""
    hard_pass = make_rule_pass_policy("hard")
    hard_play = make_rule_policy("hard")

    def _expert_act(obs: ClassicSingleAgentObservation, key: jax.Array, use_custom: bool):
        if use_custom:
            p_act = custom_heuristic_pass(obs.match, key)
            c_act = custom_heuristic_play(obs.match, key)
        else:
            p_act = hard_pass(obs.match, key)
            c_act = hard_play(obs.match.game, key)
        slot_act = jnp.argmax(obs.play_hand_cards == c_act).astype(jnp.int32)
        return jnp.where(obs.match.phase == PASS, p_act, slot_act)

    @jax.jit
    def bc_iter(t_params, opt_state, dummy_opp, g_states, g_obs, g_omni, rng_key):
        def collect(carry, _):
            st_t, ob_t, om_t, key = carry
            key, tk, rk = jax.random.split(key, 3)
            obs_l, om_l, act_l, pass_l = [], [], [], []
            nst, nob, nom = [], [], []
            for idx, ((_, step_fn), st, ob, om) in enumerate(zip(env_groups, st_t, ob_t, om_t)):
                n_env = ob.play_hand_cards.shape[0]
                t_keys = jax.random.split(jax.random.fold_in(tk, idx), n_env)
                r_keys = jax.random.split(jax.random.fold_in(rk, idx), n_env)
                use_custom = (idx % 2) == 1
                e_acts = jax.vmap(lambda o, k: _expert_act(o, k, use_custom))(ob, t_keys)
                ns, no, no_m, _, _, _, _ = step_fn(st, e_acts, dummy_opp, r_keys)
                nst.append(ns)
                nob.append(no)
                nom.append(no_m)
                obs_l.append(ob)
                om_l.append(om)
                act_l.append(e_acts)
                pass_l.append(ob.match.phase == PASS)
            return (tuple(nst), tuple(nob), tuple(nom), key), (
                jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *obs_l),
                jnp.concatenate(om_l, axis=0),
                jnp.concatenate(act_l, axis=0),
                jnp.concatenate(pass_l, axis=0),
            )

        (g_states, g_obs, g_omni, rng_key), (all_obs, all_om, all_act, all_pass) = jax.lax.scan(
            collect, (g_states, g_obs, g_omni, rng_key), None, length=bc_rollout_steps
        )
        n_tot = all_act.size
        flat_obs = jax.tree.map(lambda x: x.reshape((n_tot, *x.shape[2:])), all_obs)
        flat_om = all_om.reshape((n_tot, all_om.shape[-1]))
        flat_act = all_act.reshape((n_tot,))
        flat_pass = all_pass.reshape((n_tot,))

        num_mb = 8
        mb_sz = n_tot // num_mb

        def ep_body(carry, _):
            p, opt, key = carry
            key, pk = jax.random.split(key)
            mb_idxs = jax.random.permutation(pk, n_tot).reshape((num_mb, mb_sz))

            def mb_step(inner, idxs):
                w, o_st = inner
                mb_o = jax.tree.map(lambda x: x[idxs], flat_obs)
                mb_om = flat_om[idxs]
                mb_a = flat_act[idxs]
                mb_p = flat_pass[idxs]
                mb_f = extract_features_batch(mb_o)

                def ce_loss(weights):
                    p_l, pl_l, _ = forward_omni_teacher(weights, mb_o, mb_f, mb_om)
                    p_lp = jax.nn.log_softmax(jnp.where(mb_o.pass_action_mask, p_l, -1e9), axis=-1)
                    pl_lp = jax.nn.log_softmax(jnp.where(mb_o.play_action_mask, pl_l, -1e9), axis=-1)
                    safe_pl = jnp.clip(mb_a, 0, HAND_SIZE - 1)
                    nll = jnp.where(
                        mb_p,
                        -jnp.take_along_axis(p_lp, mb_a[:, None], axis=-1).squeeze(-1),
                        -jnp.take_along_axis(pl_lp, safe_pl[:, None], axis=-1).squeeze(-1),
                    )
                    acc = jnp.mean(
                        jnp.where(
                            mb_p,
                            jnp.argmax(jnp.where(mb_o.pass_action_mask, p_l, -1e9), axis=-1) == mb_a,
                            jnp.argmax(jnp.where(mb_o.play_action_mask, pl_l, -1e9), axis=-1) == safe_pl,
                        )
                    )
                    return jnp.mean(nll), acc

                (loss, acc), grads = jax.value_and_grad(ce_loss, has_aux=True)(w)
                w, o_st = adam_update(w, grads, o_st, lr=bc_lr)
                return (w, o_st), (loss, acc)

            (p, opt), (ls, acs) = jax.lax.scan(mb_step, (p, opt), mb_idxs)
            return (p, opt, key), (jnp.mean(ls), jnp.mean(acs))

        (t_params, opt_state, rng_key), (ls, acs) = jax.lax.scan(
            ep_body, (t_params, opt_state, rng_key), None, length=2
        )
        return t_params, opt_state, g_states, g_obs, g_omni, rng_key, jnp.mean(ls), jnp.mean(acs)

    return bc_iter


# ---------------------------------------------------------------------------
# 3. Stage 1b: Omniscient Teacher PPO Step
# ---------------------------------------------------------------------------


class TeacherTransition(NamedTuple):
    obs: ClassicSingleAgentObservation
    omni: jax.Array
    action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    reward: jax.Array
    done: jax.Array
    is_pass: jax.Array


def make_teacher_ppo_step(
    env_groups: tuple,
    group_sizes: tuple[int, ...],
    rollout_steps: int = 56,
    ppo_epochs: int = 4,
    num_minibatches: int = 8,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef_play: float = 0.01,
    ent_coef_pass: float = 0.005,
    target_kl: float = 0.025,
):
    total_envs = sum(group_sizes)
    batch_size = total_envs * rollout_steps
    minibatch_size = batch_size // num_minibatches
    offsets = []
    cur = 0
    for sz in group_sizes:
        offsets.append((cur, cur + sz))
        cur += sz

    @jax.jit
    def teacher_iter(t_params, opt_state, dummy_opp, g_states, g_obs, g_omni, rng_key, curr_lr):
        def rollout_body(carry, _):
            st_t, ob_t, om_t, key = carry
            key, act_key, reset_key = jax.random.split(key, 3)

            flat_obs = jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *ob_t)
            flat_omni = jnp.concatenate(om_t, axis=0)
            feats = extract_features_batch(flat_obs)

            pass_l, play_l, vals = forward_omni_teacher(t_params, flat_obs, feats, flat_omni)
            is_pass = flat_obs.match.phase == PASS
            m_pass, pass_lp, _, _ = _masked_dist(pass_l, flat_obs.pass_action_mask)
            m_play, play_lp, _, play_ent = _masked_dist(play_l, flat_obs.play_action_mask)

            p_act = jax.random.categorical(act_key, m_pass, axis=-1)
            pl_act = jax.random.categorical(act_key, m_play, axis=-1)
            acts = jnp.where(is_pass, p_act, pl_act).astype(jnp.int32)
            lps = jnp.where(
                is_pass,
                jnp.take_along_axis(pass_lp, p_act[:, None], axis=-1).squeeze(-1),
                jnp.take_along_axis(play_lp, pl_act[:, None], axis=-1).squeeze(-1),
            )

            nst, nob, nom, rw_l, dn_l, dl_l, mn_l = [], [], [], [], [], [], []
            for g_idx, ((_, step_fn), st, (lo, hi)) in enumerate(zip(env_groups, st_t, offsets)):
                r_keys = jax.random.split(jax.random.fold_in(reset_key, g_idx), hi - lo)
                ns, no, no_m, rw, dn, dl, sm = step_fn(st, acts[lo:hi], dummy_opp, r_keys)
                nst.append(ns)
                nob.append(no)
                nom.append(no_m)
                rw_l.append(rw)
                dn_l.append(dn)
                dl_l.append(dl)
                mn_l.append(sm)

            raw_r = jnp.concatenate(rw_l, axis=0)
            tr = TeacherTransition(
                obs=flat_obs, omni=flat_omni, action=acts, log_prob=lps,
                value=vals, reward=raw_r / 26.0, done=jnp.concatenate(dn_l, axis=0), is_pass=is_pass,
            )
            return (tuple(nst), tuple(nob), tuple(nom), key), (
                tr, raw_r, jnp.concatenate(dl_l, axis=0), jnp.concatenate(mn_l, axis=0), play_ent
            )

        (g_states, g_obs, g_omni, rng_key), (traj, raw_r, deals, moons, _) = jax.lax.scan(
            rollout_body, (g_states, g_obs, g_omni, rng_key), None, length=rollout_steps
        )

        flat_last_obs = jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *g_obs)
        flat_last_omni = jnp.concatenate(g_omni, axis=0)
        _, _, last_v = forward_omni_teacher(
            t_params, flat_last_obs, extract_features_batch(flat_last_obs), flat_last_omni
        )

        def gae_body(carry, tr: TeacherTransition):
            gae, next_v = carry
            nd = 1.0 - tr.done.astype(jnp.float32)
            delta = tr.reward + gamma * next_v * nd - tr.value
            gae = delta + gamma * gae_lambda * nd * gae
            return (gae, tr.value), (gae, gae + tr.value)

        _, (advs, rets) = jax.lax.scan(gae_body, (jnp.zeros_like(last_v), last_v), traj, reverse=True)
        flat_traj = jax.tree.map(lambda x: x.reshape((batch_size, *x.shape[2:])), traj)
        flat_adv = advs.reshape((batch_size,))
        flat_ret = rets.reshape((batch_size,))

        def ppo_epoch(carry, _):
            p, opt, key, stopped = carry
            key, pk = jax.random.split(key)
            mb_idxs = jax.random.permutation(pk, batch_size).reshape((num_minibatches, minibatch_size))

            def run_ep(_):
                def mb_step(inner, idxs):
                    w, o_st = inner
                    mb_tr = jax.tree.map(lambda x: x[idxs], flat_traj)
                    mb_adv = flat_adv[idxs]
                    mb_ret = flat_ret[idxs]
                    mb_adv = (mb_adv - jnp.mean(mb_adv)) / (jnp.std(mb_adv) + 1e-8)
                    mb_feats = extract_features_batch(mb_tr.obs)

                    def loss_fn(weights):
                        pass_l, play_l, v_pred = forward_omni_teacher(weights, mb_tr.obs, mb_feats, mb_tr.omni)
                        _, pass_lp, _, pass_ent = _masked_dist(pass_l, mb_tr.obs.pass_action_mask)
                        _, play_lp, _, play_ent = _masked_dist(play_l, mb_tr.obs.play_action_mask)
                        safe_pl = jnp.clip(mb_tr.action, 0, HAND_SIZE - 1)
                        new_lp = jnp.where(
                            mb_tr.is_pass,
                            jnp.take_along_axis(pass_lp, mb_tr.action[:, None], axis=-1).squeeze(-1),
                            jnp.take_along_axis(play_lp, safe_pl[:, None], axis=-1).squeeze(-1),
                        )
                        log_r = new_lp - mb_tr.log_prob
                        ratio = jnp.exp(log_r)
                        approx_kl = jnp.mean((ratio - 1.0) - log_r)
                        pg = -jnp.mean(
                            jnp.minimum(
                                ratio * mb_adv,
                                jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv,
                            )
                        )
                        vc = mb_tr.value + jnp.clip(v_pred - mb_tr.value, -clip_eps, clip_eps)
                        vf = 0.5 * jnp.mean(
                            jnp.maximum(jnp.square(v_pred - mb_ret), jnp.square(vc - mb_ret))
                        )
                        ent = jnp.mean(
                            jnp.where(mb_tr.is_pass, ent_coef_pass * pass_ent, ent_coef_play * play_ent)
                        )
                        return pg + vf_coef * vf - ent, (vf, approx_kl)

                    (loss, (vf_l, kl_v)), grads = jax.value_and_grad(loss_fn, has_aux=True)(w)
                    w, o_st = adam_update(w, grads, o_st, lr=curr_lr)
                    return (w, o_st), (vf_l, kl_v)

                (p_o, opt_o), (vfs, kls) = jax.lax.scan(mb_step, (p, opt), mb_idxs)
                return p_o, opt_o, jnp.mean(kls) > target_kl, (jnp.mean(vfs), jnp.mean(kls))

            def skip_ep(_):
                z = jnp.asarray(0.0, dtype=jnp.float32)
                return p, opt, jnp.asarray(True), (z, z)

            p_o, opt_o, nxt_stop, m = jax.lax.cond(stopped, skip_ep, run_ep, operand=None)
            return (p_o, opt_o, key, nxt_stop), m

        (t_params, opt_state, rng_key, _), m = jax.lax.scan(
            ppo_epoch, (t_params, opt_state, rng_key, jnp.asarray(False)), None, length=ppo_epochs
        )
        lo0, hi0 = offsets[0]
        g0_pen = -jnp.sum(raw_r[:, lo0:hi0]) / jnp.maximum(jnp.sum(deals[:, lo0:hi0]), 1)
        all_pen = -jnp.sum(raw_r) / jnp.maximum(jnp.sum(deals), 1)
        moon_r = jnp.sum(moons) / jnp.maximum(jnp.sum(deals), 1)
        return (
            t_params, opt_state, g_states, g_obs, g_omni, rng_key,
            (g0_pen, all_pen, moon_r, jnp.mean(m[0]), jnp.mean(m[1])),
        )

    return teacher_iter


# ---------------------------------------------------------------------------
# 3. Stage 2: Student 3-Phase Hybrid OPD + Dual-Critic PPO Step
# ---------------------------------------------------------------------------


class StudentTransition(NamedTuple):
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


def make_student_opd_ppo_step(
    env_groups: tuple,
    group_sizes: tuple[int, ...],
    rollout_steps: int = 56,
    ppo_epochs: int = 4,
    num_minibatches: int = 8,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef_play: float = 0.01,
    ent_coef_pass: float = 0.005,
    teacher_temp: float = 1.5,
    pass_loss_weight: float = 1.5,
):
    total_envs = sum(group_sizes)
    batch_size = total_envs * rollout_steps
    minibatch_size = batch_size // num_minibatches
    offsets = []
    cur = 0
    for sz in group_sizes:
        offsets.append((cur, cur + sz))
        cur += sz

    @jax.jit
    def student_iter(
        s_params,
        opt_state,
        teacher_params,
        opp_actor_params,
        g_states,
        g_obs,
        g_omni,
        rng_key,
        curr_lr,
        opd_coef,
        ppo_coef,
    ):
        # 1. Rollout ON-POLICY with the partial-observation Student!
        def rollout_body(carry, _):
            st_t, ob_t, om_t, key = carry
            key, act_key, reset_key = jax.random.split(key, 3)

            flat_obs = jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *ob_t)
            flat_omni = jnp.concatenate(om_t, axis=0)
            feats = extract_features_batch(flat_obs)

            pass_l, play_l = forward_actor_from_features(s_params["actor"], feats)
            v_used, v_loc, v_omn = forward_critic(
                s_params["critic"], feats.global_feat, flat_omni, "dual"
            )

            is_pass = flat_obs.match.phase == PASS
            m_pass, pass_lp, _, _ = _masked_dist(pass_l, flat_obs.pass_action_mask)
            m_play, play_lp, _, play_ent = _masked_dist(play_l, flat_obs.play_action_mask)

            p_act = jax.random.categorical(act_key, m_pass, axis=-1)
            pl_act = jax.random.categorical(act_key, m_play, axis=-1)
            acts = jnp.where(is_pass, p_act, pl_act).astype(jnp.int32)
            lps = jnp.where(
                is_pass,
                jnp.take_along_axis(pass_lp, p_act[:, None], axis=-1).squeeze(-1),
                jnp.take_along_axis(play_lp, pl_act[:, None], axis=-1).squeeze(-1),
            )

            nst, nob, nom, rw_l, dn_l, dl_l, mn_l = [], [], [], [], [], [], []
            for g_idx, ((_, step_fn), st, (lo, hi)) in enumerate(zip(env_groups, st_t, offsets)):
                r_keys = jax.random.split(jax.random.fold_in(reset_key, g_idx), hi - lo)
                ns, no, no_m, rw, dn, dl, sm = step_fn(st, acts[lo:hi], opp_actor_params, r_keys)
                nst.append(ns)
                nob.append(no)
                nom.append(no_m)
                rw_l.append(rw)
                dn_l.append(dn)
                dl_l.append(dl)
                mn_l.append(sm)

            raw_r = jnp.concatenate(rw_l, axis=0)
            tr = StudentTransition(
                obs=flat_obs, omni=flat_omni, action=acts, log_prob=lps,
                v_used=v_used, v_local=v_loc, v_omni=v_omn,
                reward=raw_r / 26.0, done=jnp.concatenate(dn_l, axis=0), is_pass=is_pass,
            )
            return (tuple(nst), tuple(nob), tuple(nom), key), (
                tr, raw_r, jnp.concatenate(dl_l, axis=0), jnp.concatenate(mn_l, axis=0), play_ent
            )

        (g_states, g_obs, g_omni, rng_key), (traj, raw_r, deals, moons, r_ent) = jax.lax.scan(
            rollout_body, (g_states, g_obs, g_omni, rng_key), None, length=rollout_steps
        )

        # Adaptive Play Entropy during PPO phase
        play_mask_f = (~traj.is_pass).astype(jnp.float32)
        play_ent_mean = jnp.sum(r_ent * play_mask_f) / jnp.maximum(jnp.sum(play_mask_f), 1.0)
        eff_ent_play = jnp.where(play_ent_mean < 0.3, ent_coef_play * 2.0, ent_coef_play)

        # 2. GAE using Dual Critic
        flat_last_obs = jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *g_obs)
        flat_last_omni = jnp.concatenate(g_omni, axis=0)
        last_feats = extract_features_batch(flat_last_obs)
        last_v, _, _ = forward_critic(s_params["critic"], last_feats.global_feat, flat_last_omni, "dual")

        def gae_body(carry, tr: StudentTransition):
            gae, next_v = carry
            nd = 1.0 - tr.done.astype(jnp.float32)
            delta = tr.reward + gamma * next_v * nd - tr.v_used
            gae = delta + gamma * gae_lambda * nd * gae
            return (gae, tr.v_used), (gae, gae + tr.v_used)

        _, (advs, rets) = jax.lax.scan(gae_body, (jnp.zeros_like(last_v), last_v), traj, reverse=True)
        flat_traj = jax.tree.map(lambda x: x.reshape((batch_size, *x.shape[2:])), traj)
        flat_adv = advs.reshape((batch_size,))
        flat_ret = rets.reshape((batch_size,))

        # 3. 3-Phase Hybrid OPD (Soft Forward KL) + Dual-Critic PPO
        def epoch_body(carry, _):
            p, opt, key = carry
            key, pk = jax.random.split(key)
            mb_idxs = jax.random.permutation(pk, batch_size).reshape((num_minibatches, minibatch_size))

            def mb_step(inner, idxs):
                w, o_st = inner
                mb_tr = jax.tree.map(lambda x: x[idxs], flat_traj)
                mb_adv = flat_adv[idxs]
                mb_ret = flat_ret[idxs]
                mb_feats = extract_features_batch(mb_tr.obs)

                # Separate Pass / Play Advantage Normalization
                is_p = mb_tr.is_pass.astype(jnp.float32)
                is_pl = 1.0 - is_p
                p_cnt = jnp.maximum(jnp.sum(is_p), 1.0)
                pl_cnt = jnp.maximum(jnp.sum(is_pl), 1.0)
                p_m = jnp.sum(mb_adv * is_p) / p_cnt
                pl_m = jnp.sum(mb_adv * is_pl) / pl_cnt
                p_s = jnp.sqrt(jnp.sum(jnp.square(mb_adv - p_m) * is_p) / p_cnt + 1e-8)
                pl_s = jnp.sqrt(jnp.sum(jnp.square(mb_adv - pl_m) * is_pl) / pl_cnt + 1e-8)
                norm_adv = jnp.where(mb_tr.is_pass, (mb_adv - p_m) / p_s, (mb_adv - pl_m) / pl_s)

                # Frozen Omniscient Teacher Soft Targets (temp=1.5)
                t_pass_l, t_play_l, _ = jax.lax.stop_gradient(
                    forward_omni_teacher(teacher_params, mb_tr.obs, mb_feats, mb_tr.omni)
                )
                _, t_pass_lp, t_pass_p, _ = _masked_dist(
                    t_pass_l / teacher_temp, mb_tr.obs.pass_action_mask
                )
                _, t_play_lp, t_play_p, _ = _masked_dist(
                    t_play_l / teacher_temp, mb_tr.obs.play_action_mask
                )

                def loss_fn(weights):
                    s_pass_l, s_play_l = forward_actor_from_features(weights["actor"], mb_feats)
                    _, vl_pred, vo_pred = forward_critic(
                        weights["critic"], mb_feats.global_feat, mb_tr.omni, "dual"
                    )
                    _, s_pass_lp, _, s_pass_ent = _masked_dist(s_pass_l, mb_tr.obs.pass_action_mask)
                    _, s_play_lp, _, s_play_ent = _masked_dist(s_play_l, mb_tr.obs.play_action_mask)

                    # A. Trick-Progressive Soft Forward KL Distillation:
                    # Lighter on early hidden tricks (0.4x at trick 0), stronger on mid/endgame
                    # tricks (1.0x at trick 12) where Student can realize Teacher's exact card-counting!
                    trick_w = 0.4 + 0.6 * (mb_tr.obs.match.game.trick_index.astype(jnp.float32) / 12.0)
                    kl_pass = jnp.sum(
                        t_pass_p * jnp.where(mb_tr.obs.pass_action_mask, t_pass_lp - s_pass_lp, 0.0),
                        axis=-1,
                    )
                    kl_play = jnp.sum(
                        t_play_p * jnp.where(mb_tr.obs.play_action_mask, t_play_lp - s_play_lp, 0.0),
                        axis=-1,
                    )
                    step_w = jnp.where(mb_tr.is_pass, pass_loss_weight, 1.0)
                    opd_w_per_step = jnp.where(mb_tr.is_pass, pass_loss_weight, trick_w)
                    opd_loss = jnp.mean(opd_w_per_step * jnp.where(mb_tr.is_pass, kl_pass, kl_play))

                    t_top_p = jnp.argmax(jnp.where(mb_tr.obs.pass_action_mask, t_pass_l, -1e9), axis=-1)
                    s_top_p = jnp.argmax(jnp.where(mb_tr.obs.pass_action_mask, s_pass_l, -1e9), axis=-1)
                    t_top_pl = jnp.argmax(jnp.where(mb_tr.obs.play_action_mask, t_play_l, -1e9), axis=-1)
                    s_top_pl = jnp.argmax(jnp.where(mb_tr.obs.play_action_mask, s_play_l, -1e9), axis=-1)
                    match_acc = jnp.mean(jnp.where(mb_tr.is_pass, t_top_p == s_top_p, t_top_pl == s_top_pl))

                    # B. PPO Clipped Loss
                    safe_pl = jnp.clip(mb_tr.action, 0, HAND_SIZE - 1)
                    new_lp = jnp.where(
                        mb_tr.is_pass,
                        jnp.take_along_axis(s_pass_lp, mb_tr.action[:, None], axis=-1).squeeze(-1),
                        jnp.take_along_axis(s_play_lp, safe_pl[:, None], axis=-1).squeeze(-1),
                    )
                    ratio = jnp.exp(new_lp - mb_tr.log_prob)
                    pg_loss = -jnp.mean(
                        step_w
                        * jnp.minimum(
                            ratio * norm_adv,
                            jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * norm_adv,
                        )
                    )

                    # C. Dual Critic Loss (always active from Iter 1 for Critic warmup!)
                    vl_c = mb_tr.v_local + jnp.clip(vl_pred - mb_tr.v_local, -clip_eps, clip_eps)
                    vf_l = 0.5 * jnp.mean(
                        jnp.maximum(jnp.square(vl_pred - mb_ret), jnp.square(vl_c - mb_ret))
                    )
                    vo_c = mb_tr.v_omni + jnp.clip(vo_pred - mb_tr.v_omni, -clip_eps, clip_eps)
                    vf_o = 0.5 * jnp.mean(
                        jnp.maximum(jnp.square(vo_pred - mb_ret), jnp.square(vo_c - mb_ret))
                    )
                    ent_bonus = jnp.mean(
                        jnp.where(mb_tr.is_pass, ent_coef_pass * s_pass_ent, eff_ent_play * s_play_ent)
                    )

                    total = opd_coef * opd_loss + ppo_coef * (pg_loss - ent_bonus) + vf_coef * (vf_l + vf_o)
                    return total, (opd_loss, match_acc, vf_l, vf_o)

                (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(w)
                w, o_st = adam_update(w, grads, o_st, lr=curr_lr)
                return (w, o_st), aux

            (p, opt), auxs = jax.lax.scan(mb_step, (p, opt), mb_idxs)
            return (p, opt, key), tuple(jnp.mean(a) for a in auxs)

        (s_params, opt_state, rng_key), ep_aux = jax.lax.scan(
            epoch_body, (s_params, opt_state, rng_key), None, length=ppo_epochs
        )

        lo0, hi0 = offsets[0]
        g0_pen = -jnp.sum(raw_r[:, lo0:hi0]) / jnp.maximum(jnp.sum(deals[:, lo0:hi0]), 1)
        all_pen = -jnp.sum(raw_r) / jnp.maximum(jnp.sum(deals), 1)
        moon_r = jnp.sum(moons) / jnp.maximum(jnp.sum(deals), 1)
        return (
            s_params, opt_state, g_states, g_obs, g_omni, rng_key,
            (
                g0_pen, all_pen, moon_r, play_ent_mean,
                jnp.mean(ep_aux[0]),  # opd_kl
                jnp.mean(ep_aux[1]),  # teacher_match_acc
                jnp.mean(ep_aux[2]),  # vf_local
                jnp.mean(ep_aux[3]),  # vf_omni
            ),
        )

    return student_iter


# ---------------------------------------------------------------------------
# 4. Greedy Evaluators (Teacher & Student)
# ---------------------------------------------------------------------------


def make_greedy_eval(
    opp_kind: str,
    is_teacher: bool,
    external_sub: heart.Submission | None = None,
    num_envs: int = 128,
    steps: int = 140,
):
    reset_batch, step_batch = make_batched_pool_ops_v3(opp_kind, external_sub=external_sub)

    @jax.jit
    def evaluate(actor_or_teacher_params, key):
        r_keys = jax.random.split(key, num_envs)
        seats = jnp.arange(num_envs, dtype=jnp.int32) % NUM_PLAYERS
        dummy = actor_or_teacher_params
        states, obs, omni = reset_batch(r_keys, seats, dummy)

        def body(carry, step_i):
            st, ob, om = carry
            feats = extract_features_batch(ob)
            if is_teacher:
                pass_l, play_l, _ = forward_omni_teacher(actor_or_teacher_params, ob, feats, om)
            else:
                pass_l, play_l = forward_actor_from_features(actor_or_teacher_params, feats)
            p_act = jnp.argmax(jnp.where(ob.pass_action_mask, pass_l, -1e9), axis=-1).astype(jnp.int32)
            pl_act = jnp.argmax(jnp.where(ob.play_action_mask, play_l, -1e9), axis=-1).astype(jnp.int32)
            acts = jnp.where(ob.match.phase == PASS, p_act, pl_act)
            rk = jax.random.split(jax.random.fold_in(key, step_i + 1000), num_envs)
            ns, no, nom, rew, _, dl, sm = step_batch(st, acts, dummy, rk)
            return (ns, no, nom), (rew, dl, sm)

        _, (rews, deals, moons) = jax.lax.scan(body, (states, obs, omni), jnp.arange(steps))
        return (
            -jnp.sum(rews) / jnp.maximum(jnp.sum(deals), 1),
            jnp.sum(moons) / jnp.maximum(jnp.sum(deals), 1),
        )

    return evaluate


# ---------------------------------------------------------------------------
# 5. Main CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train HEART via Refined Omniscient Teacher -> 3-Phase Hybrid OPD + PPO."
    )
    parser.add_argument("--teacher-bc-steps", type=int, default=40, help="BC warm-start steps for Omni Teacher")
    parser.add_argument("--teacher-iters", type=int, default=600)
    parser.add_argument("--student-iters", type=int, default=1000)
    parser.add_argument("--total-envs", type=int, default=256)
    parser.add_argument("--rollout-steps", type=int, default=56)
    parser.add_argument("--teacher-lr", type=float, default=5e-4)
    parser.add_argument("--student-lr", type=float, default=4e-4)
    parser.add_argument("--teacher-temp", type=float, default=1.5, help="Soft target temperature (pillar #3)")
    parser.add_argument("--opd-weight", type=float, default=1.5, help="Phase 1/2 peak OPD weight")
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=10,
        help="Stop Stage 2 early after N consecutive evals without improvement in Phase 3 (0 to disable)",
    )
    parser.add_argument(
        "--early-stop-min-delta",
        type=float,
        default=0.02,
        help="Minimum Greedy composite score improvement to reset early-stopping counter",
    )
    parser.add_argument("--teacher-ckpt", type=str, default="checkpoints/omni_teacher.pkl")
    parser.add_argument(
        "--skip-teacher-train",
        action="store_true",
        help="Load an existing Omniscient Teacher checkpoint from --teacher-ckpt instead of retraining",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="submissions/my-opd-agent")
    parser.add_argument("--name", type=str, default="omni-opd-v4")
    parser.add_argument(
        "--description",
        type=str,
        default="Omniscient Teacher 3-Phase Hybrid OPD + Dual-Critic PPO (2L Set Transformer)",
    )
    parser.add_argument("--eval-league", action="store_true")
    args = parser.parse_args()

    print(
        f"[HEART Omni-OPD] Devices: {jax.devices()} | "
        f"Teacher Iters: {args.teacher_iters} | Student Iters: {args.student_iters} | Temp: {args.teacher_temp}"
    )
    key = jax.random.key(args.seed)
    key, tk, sk, rk1, rk2 = jax.random.split(key, 5)

    hj_path = Path("submissions/hyunwoo-jung/entry.bin")
    zye_path = Path("submissions/calmdown-zye/entry.bin")
    hj_sub = heart.load_submission(hj_path.read_bytes(), "hyunwoo-jung") if hj_path.exists() else None
    zye_sub = heart.load_submission(zye_path.read_bytes(), "calmdown-zye") if zye_path.exists() else None

    # Opponent Pool: 37.5% hyunwoo-jung, 25% calmdown-zye, 25% rule-hard, 12.5% custom-heuristic
    unit = args.total_envs // 8
    specs = []
    if hj_sub is not None:
        specs.append(("hyunwoo-jung", make_batched_pool_ops_v3("external", hj_sub), unit * 3))
    else:
        specs.append(("rule-hard-1", make_batched_pool_ops_v3("rule-hard"), unit * 3))
    if zye_sub is not None:
        specs.append(("calmdown-zye", make_batched_pool_ops_v3("external", zye_sub), unit * 2))
    else:
        specs.append(("rule-medium", make_batched_pool_ops_v3("rule-medium"), unit * 2))
    specs.append(("rule-hard", make_batched_pool_ops_v3("rule-hard"), unit * 2))
    specs.append(("custom-heuristic", make_batched_pool_ops_v3("custom-heuristic"), args.total_envs - unit * 7))

    g_names = tuple(s[0] for s in specs)
    g_ops = tuple(s[1] for s in specs)
    g_sizes = tuple(s[2] for s in specs)

    t_params = init_omni_teacher(tk)
    s_params = init_params(sk, hidden_dim=384, trunk_out_dim=256, slot_dim=64, num_attn_layers=2)
    print(
        f"[HEART Omni-OPD] Teacher Params: {sum(x.size for x in jax.tree.leaves(t_params)):,} (omniscient) | "
        f"Student Actor Params: {sum(x.size for x in jax.tree.leaves(s_params['actor'])):,} (private, exported)"
    )

    def _reset_pool(groups, sizes, rkey, opp_act):
        st_l, ob_l, om_l = [], [], []
        for idx, ((r_fn, _), sz) in enumerate(zip(groups, sizes)):
            rks = jax.random.split(jax.random.fold_in(rkey, idx), sz)
            seats = jnp.arange(sz, dtype=jnp.int32) % NUM_PLAYERS
            st, ob, om = r_fn(rks, seats, opp_act)
            st_l.append(st)
            ob_l.append(ob)
            om_l.append(om)
        return tuple(st_l), tuple(ob_l), tuple(om_l)

    ckpt_path = Path(args.teacher_ckpt)
    start_time = time.perf_counter()

    # ==================================================================
    # STAGE 1: Train or Load Omniscient Teacher
    # ==================================================================
    if args.skip_teacher_train and ckpt_path.exists():
        print(f"\n[Stage 1: Skipped] Loading Omniscient Teacher from {ckpt_path}...")
        frozen_teacher = load_checkpoint(ckpt_path)
    else:
        g_states, g_obs, g_omni = _reset_pool(g_ops, g_sizes, rk1, s_params["actor"])
        if args.teacher_bc_steps > 0:
            print(f"\n[Stage 1a: Omni Teacher BC Warm-Start] {args.teacher_bc_steps} steps...")
            t_bc_opt = adam_init(t_params)
            t_bc_step = make_teacher_bc_step(g_ops, bc_rollout_steps=28, bc_lr=1e-3)
            for s_idx in range(1, args.teacher_bc_steps + 1):
                t_params, t_bc_opt, g_states, g_obs, g_omni, key, b_l, b_a = t_bc_step(
                    t_params, t_bc_opt, s_params["actor"], g_states, g_obs, g_omni, key
                )
                if s_idx == 1 or s_idx % 10 == 0 or s_idx == args.teacher_bc_steps:
                    print(
                        f"  [Teacher BC] {s_idx:3d}/{args.teacher_bc_steps} | "
                        f"CE: {float(b_l):.4f} | Acc: {float(b_a)*100:5.1f}% | "
                        f"Time: {time.perf_counter() - start_time:5.1f}s"
                    )
        print(f"\n[Stage 1b: Omniscient Teacher PPO] {args.teacher_iters} iters | Pool: {dict(zip(g_names, g_sizes))}")
        t_opt = adam_init(t_params)
        t_step = make_teacher_ppo_step(g_ops, g_sizes, rollout_steps=args.rollout_steps)
        t_eval_hj = (
            make_greedy_eval("external", is_teacher=True, external_sub=hj_sub)
            if hj_sub is not None
            else make_greedy_eval("rule-hard", is_teacher=True)
        )
        t_eval_hd = make_greedy_eval("rule-hard", is_teacher=True)

        best_t_score = float("inf")
        best_t_params = jax.tree.map(jnp.array, t_params)

        for it in range(1, args.teacher_iters + 1):
            prog = it / max(1, args.teacher_iters)
            lr = jnp.asarray(args.teacher_lr * (0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * prog))), dtype=jnp.float32)
            t_params, t_opt, g_states, g_obs, g_omni, key, tm = t_step(
                t_params, t_opt, s_params["actor"], g_states, g_obs, g_omni, key, lr
            )
            g0_p, all_p, moon_r, vf_l, kl_v = (float(x) for x in tm)
            if it == 1 or it % 25 == 0 or it == args.teacher_iters:
                print(
                    f"  [Teacher] Iter {it:4d}/{args.teacher_iters} | "
                    f"vs{g_names[0][:6]}: {g0_p:5.2f} | Pool: {all_p:5.2f} | "
                    f"VF: {vf_l:.4f} | KL: {kl_v:.4f} | Moon: {moon_r*100:4.2f}% | "
                    f"Time: {time.perf_counter() - start_time:6.1f}s"
                )
            if it % args.eval_every == 0 or it == args.teacher_iters:
                hj_p, hj_m = t_eval_hj(t_params, jax.random.key(777))
                hd_p, hd_m = t_eval_hd(t_params, jax.random.key(777))
                sc = 0.7 * float(hj_p) + 0.3 * float(hd_p)
                mark = ""
                if sc < best_t_score:
                    best_t_score = sc
                    best_t_params = jax.tree.map(jnp.array, t_params)
                    mark = " *BEST TEACHER*"
                print(
                    f"    --> [Omni Teacher Greedy @ {it}] vsHJ: {float(hj_p):5.3f} (Moon {float(hj_m)*100:4.2f}%) | "
                    f"vsHard: {float(hd_p):5.3f} (Moon {float(hd_m)*100:4.2f}%){mark}"
                )

        frozen_teacher = best_t_params
        save_checkpoint(frozen_teacher, ckpt_path)
        print(f"\n[Teacher Saved] {ckpt_path} (Best Composite Score: {best_t_score:.3f})")

    # ==================================================================
    # STAGE 2: Student 3-Phase Hybrid OPD -> PPO
    # ==================================================================
    print(f"\n[Stage 2: Student 3-Phase Hybrid OPD -> PPO] {args.student_iters} iters...")
    g_states, g_obs, g_omni = _reset_pool(g_ops, g_sizes, rk2, s_params["actor"])
    s_opt = adam_init(s_params)
    s_step = make_student_opd_ppo_step(
        g_ops, g_sizes, rollout_steps=args.rollout_steps, teacher_temp=args.teacher_temp
    )
    s_eval_hj = (
        make_greedy_eval("external", is_teacher=False, external_sub=hj_sub)
        if hj_sub is not None
        else make_greedy_eval("rule-hard", is_teacher=False)
    )
    s_eval_hd = make_greedy_eval("rule-hard", is_teacher=False)

    best_s_score = float("inf")
    best_s_actor = jax.tree.map(jnp.array, s_params["actor"])
    no_improve_evals = 0

    for it in range(1, args.student_iters + 1):
        prog = it / max(1, args.student_iters)
        lr = jnp.asarray(args.student_lr * (0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * prog))), dtype=jnp.float32)

        # 3-Phase Schedule (pillar #4):
        #   Phase 1 (0% - 20%):   Pure OPD (opd=1.5, ppo=0.0) + Dual Critic warmup
        #   Phase 2 (20% - 65%):  Hybrid cosine decay (opd: 1.5 -> 0.0, ppo: 0.2 -> 1.0)
        #   Phase 3 (65% - 100%): Pure PPO independence (opd=0.0, ppo=1.0)
        if prog <= 0.20:
            phase_tag = "[P1:OPD ]"
            opd_w = args.opd_weight
            ppo_w = 0.0
        elif prog <= 0.65:
            phase_tag = "[P2:HYB ]"
            p2 = (prog - 0.20) / 0.45
            opd_w = args.opd_weight * 0.5 * (1.0 + np.cos(np.pi * p2))
            ppo_w = 0.2 + 0.8 * p2
        else:
            phase_tag = "[P3:PPO ]"
            opd_w = 0.0
            ppo_w = 1.0

        s_params, s_opt, g_states, g_obs, g_omni, key, sm = s_step(
            s_params, s_opt, frozen_teacher, s_params["actor"],
            g_states, g_obs, g_omni, key, lr,
            jnp.asarray(opd_w, dtype=jnp.float32),
            jnp.asarray(ppo_w, dtype=jnp.float32),
        )
        g0_p, all_p, moon_r, p_ent, opd_kl, t_acc, vf_l, vf_o = (float(x) for x in sm)

        if it == 1 or it % 25 == 0 or it == args.student_iters:
            print(
                f"  [Student] Iter {it:4d}/{args.student_iters} {phase_tag} | "
                f"vs{g_names[0][:6]}: {g0_p:5.2f} | Pool: {all_p:5.2f} | "
                f"OPD_KL: {opd_kl:.3f} (a={opd_w:.2f}, b={ppo_w:.2f}) | T_Acc: {t_acc*100:4.1f}% | "
                f"Ent: {p_ent:.2f} | VF: {vf_l:.3f}/{vf_o:.3f} | Time: {time.perf_counter() - start_time:6.1f}s"
            )
        if it % args.eval_every == 0 or it == args.student_iters:
            hj_p, hj_m = s_eval_hj(s_params["actor"], jax.random.key(999))
            hd_p, hd_m = s_eval_hd(s_params["actor"], jax.random.key(999))
            sc = 0.7 * float(hj_p) + 0.3 * float(hd_p)
            mark = ""
            if sc < best_s_score - args.early_stop_min_delta:
                best_s_score = sc
                best_s_actor = jax.tree.map(jnp.array, s_params["actor"])
                no_improve_evals = 0
                mark = " *BEST STUDENT*"
            elif sc < best_s_score:
                best_s_score = sc
                best_s_actor = jax.tree.map(jnp.array, s_params["actor"])
                mark = " *BEST*"
                if prog > 0.65:
                    no_improve_evals += 1
            else:
                if prog > 0.65:
                    no_improve_evals += 1
            print(
                f"    --> [Student Greedy @ {it}] vsHJ: {float(hj_p):5.3f} (Moon {float(hj_m)*100:4.2f}%) | "
                f"vsHard: {float(hd_p):5.3f} (Moon {float(hd_m)*100:4.2f}%) | Score: {sc:5.3f}{mark}"
                + (
                    f" [P3 no_improve={no_improve_evals}/{args.early_stop_patience}]"
                    if args.early_stop_patience > 0 and prog > 0.65
                    else ""
                )
            )
            if (
                args.early_stop_patience > 0
                and prog > 0.65
                and no_improve_evals >= args.early_stop_patience
            ):
                print(
                    f"\n[Early Stopping] Triggered at Iter {it}/{args.student_iters} "
                    f"(no improvement >= {args.early_stop_min_delta} for {no_improve_evals} evals in Phase 3). "
                    f"Best Score: {best_s_score:.3f}"
                )
                break

    # ==================================================================
    # STAGE 3: Export Private Student Actor & Official League Evaluation
    # ==================================================================
    out_path = Path(args.output_dir)
    entry = heart.save_submission(
        make_exportable_policy(best_s_actor),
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
        for sub_name in ("hyunwoo-jung", "calmdown-zye", "my-opd-v2", "my-v2-large", "my-v2-agent"):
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
