"""Unit and learning mechanics tests for D8 Factorized Discrete SAC (3-Action Per-GOP)."""
from dataclasses import asdict
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from vvcrl.config import (
    BUDGET_VALUE_SCALE,
    D51_REWARD,
    D8_BG_LO_BINS,
    D8_SAC_ALPHA_MAX,
    D8_SAC_ALPHA_MIN,
    D8_SAC_STATE,
    D8_STATE,
    QG_NX,
    QG_NY,
    Profile,
    digest,
    is_d8,
    is_d8_sac,
    is_pergop,
    resolve_ppo_config,
    resolve_reward_config,
    transitions_per_episode,
)
from vvcrl.model import ActorCritic, model_hash
from vvcrl.ppo import PPO, residual_mechanics_ok
from vvcrl.reward import RatePrices
from vvcrl.sac import FactorizedDiscreteSAC, ReplayBuffer, make_learner
from vvcrl.train import load_checkpoint, save_checkpoint


class TestD8FactorizedDiscreteSAC(unittest.TestCase):
    def test_d8_sac_config_and_actor_warmstart_parity_with_d8_ppo(self):
        self.assertTrue(is_d8(D8_SAC_STATE))
        self.assertTrue(is_d8_sac(D8_SAC_STATE))
        self.assertFalse(is_d8_sac(D8_STATE))
        self.assertTrue(is_pergop(D8_SAC_STATE))
        self.assertEqual(transitions_per_episode(D8_SAC_STATE, Profile(frames=256)), 8)

        rew = resolve_reward_config(D8_SAC_STATE)
        self.assertEqual(rew.version, D51_REWARD)
        self.assertFalse(rew.relative_train_cap)
        self.assertAlmostEqual(rew.rate_save_coef, 0.08)

        cfg_sac = resolve_ppo_config(D8_SAC_STATE)
        self.assertEqual(cfg_sac.minibatch, 64)
        self.assertEqual(cfg_sac.epochs, 8)

        # Identical Actor architecture & warm-start weights under same seed
        torch.manual_seed(20261120)
        m_ppo = ActorCritic(D8_STATE)
        torch.manual_seed(20261120)
        m_sac = ActorCritic(D8_SAC_STATE)
        self.assertEqual(model_hash(m_ppo), model_hash(m_sac))

        self.assertIsInstance(make_learner(m_ppo), PPO)
        self.assertIsInstance(make_learner(m_sac), FactorizedDiscreteSAC)

    def test_replay_buffer_next_state_alignment_and_ring_wrap(self):
        buf = ReplayBuffer(capacity=10)
        n = 8
        x = np.arange(n * 9 * QG_NY * QG_NX, dtype=np.float32).reshape(n, 9, QG_NY, QG_NX)
        g = np.arange(n * 23, dtype=np.float32).reshape(n, 23)
        actions = np.zeros((n, 7), dtype=np.int64)
        reward = np.linspace(-1.0, 2.0, n, dtype=np.float32)
        done = np.zeros(n, dtype=bool)
        done[3] = True
        done[7] = True
        batch = {
            'x': x,
            'g': g,
            'actions': actions,
            'reward': reward,
            'done': done,
            'aux_target': np.zeros((n, QG_NY, QG_NX), np.float32),
            'aux_weight': np.ones((n, QG_NY, QG_NX), np.float32),
        }
        buf.add_rollout(batch)
        self.assertEqual(len(buf), 8)
        # Non-terminal transitions point to exact t+1 state
        np.testing.assert_allclose(buf.next_x[0].numpy(), x[1])
        np.testing.assert_allclose(buf.next_g[2].numpy(), g[3])
        self.assertTrue(bool(buf.done[3]))
        self.assertTrue(bool(buf.done[7]))

        # Ring wrap preserves capacity=10
        buf.add_rollout(batch)
        self.assertEqual(len(buf), 10)
        sd = buf.state_dict()
        buf2 = ReplayBuffer(capacity=10)
        buf2.load_state_dict(sd)
        self.assertEqual(len(buf2), 10)
        self.assertTrue(torch.equal(buf.x, buf2.x))
        self.assertTrue(torch.equal(buf.actions, buf2.actions))

    def test_sac_preflight_batch_updates_all_heads_and_checkpoint_roundtrip(self):
        torch.manual_seed(99)
        rng = np.random.default_rng(99)
        model = ActorCritic(D8_SAC_STATE)
        cfg = resolve_ppo_config(D8_SAC_STATE)
        learner = make_learner(model, cfg)
        self.assertIsInstance(learner, FactorizedDiscreteSAC)

        for n in (16, 64):
            x = np.zeros((n, 9, QG_NY, QG_NX), np.float32)
            x[:, 0] = rng.uniform(0.0, 1.0, (n, QG_NY, QG_NX)).astype(np.float32)
            x[:, 6] = 1.0
            g = rng.uniform(-0.3, 0.3, (n, 23)).astype(np.float32)
            g[:, 6] = 0.0
            g[:, 7] = 1.0
            g[:, 8] = 1.0
            g[:, 9] = 0.0
            g[:, 10] = 0.0
            g[:, 14] = 0.1
            g[:, 18] = rng.uniform(-0.05, 0.15, n).astype(np.float32)

            actions, logp, vals = [], [], []
            for i in range(n):
                o = model.act(x[i], g[i], deterministic=False)
                actions.append(o['actions'])
                logp.append(float(o['log_prob']))
                vals.append(float(o['value']))
            done = np.zeros(n, dtype=bool)
            done[7::8] = True
            rewards = rng.normal(0.0, 1.0, n).astype(np.float32)
            batch = {
                'x': x,
                'g': g,
                'actions': np.asarray(actions, np.int64),
                'log_prob': np.asarray(logp, np.float32),
                'value': np.asarray(vals, np.float32),
                'reward': rewards,
                'done': done,
                'aux_target': rng.uniform(0.0, 1.0, (n, QG_NY, QG_NX)).astype(np.float32),
                'aux_weight': np.ones((n, QG_NY, QG_NX), np.float32),
            }
            before = model_hash(model)
            with tempfile.TemporaryDirectory() as td:
                sig_p = Path(td) / 'signals.npz'
                stats = learner.update(batch, diagnostics_path=sig_p)
                self.assertTrue(sig_p.is_file())
            self.assertNotEqual(model_hash(model), before)
            self.assertLessEqual(stats['replay_logprob_error'], 2e-5)
            self.assertLessEqual(stats['replay_value_error'], 2e-5)
            self.assertGreater(stats['actor_head_change'], 0.0)
            self.assertGreater(stats['critic_head_change'], 0.0)
            self.assertGreater(stats['policy_head_gradient_norm'], 0.0)
            self.assertTrue(residual_mechanics_ok(model, stats))
            self.assertTrue(np.isfinite(stats['q_loss']))
            self.assertTrue(np.isfinite(stats['actor_loss']))
            self.assertGreaterEqual(stats['alpha'], D8_SAC_ALPHA_MIN - 1e-6)
            self.assertLessEqual(stats['alpha'], D8_SAC_ALPHA_MAX + 1e-6)
            self.assertGreaterEqual(stats['kl_to_init'], 0.0)

        # Checkpoint save + weights_only=True reload preserves full SAC learner state & Test30 loader
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / 'd8_sac.pt'
            prices = RatePrices()
            bind = {'source': 'test_d8_sac', 'state_version': D8_SAC_STATE, 'ppo': asdict(learner.config)}
            save_checkpoint(ckpt, model, learner, prices, 2, 16, bind, None, 20261120)

            restored = ActorCritic(D8_SAC_STATE)
            restored_sac = make_learner(restored, cfg)
            loaded = load_checkpoint(ckpt, restored, restored_sac, bind)
            self.assertEqual(loaded['episodes'], 16)
            self.assertEqual(model_hash(model), model_hash(restored))
            self.assertEqual(len(restored_sac.buffer), len(learner.buffer))
            self.assertEqual(restored_sac.update_count, learner.update_count)
            self.assertTrue(torch.allclose(restored_sac.log_alpha.detach(), learner.log_alpha.detach()))
            for k in learner.q1.state_dict():
                self.assertTrue(torch.equal(restored_sac.q1.state_dict()[k], learner.q1.state_dict()[k]))

            eval_path = Path(__file__).resolve().parents[1] / 'scripts' / 'eval_heldout_test30.py'
            spec = importlib.util.spec_from_file_location('eval_test30_sac', eval_path)
            ev = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ev)
            ev_m, ev_sv, _, _ = ev.load_frozen_policy(ckpt, expected_sha256=digest(ckpt))
            self.assertEqual(ev_sv, D8_SAC_STATE)
            self.assertEqual(model_hash(ev_m), model_hash(model))

    def test_sac_learns_higher_reward_discrete_bin_on_synthetic_task(self):
        torch.manual_seed(7)
        rng = np.random.default_rng(7)
        model = ActorCritic(D8_SAC_STATE)
        cfg = resolve_ppo_config(D8_SAC_STATE)
        learner = FactorizedDiscreteSAC(model, cfg)

        target_bg_idx = D8_BG_LO_BINS.index(6)
        n = 64
        x_eval = torch.zeros((4, 9, QG_NY, QG_NX), dtype=torch.float32)
        x_eval[:, 6] = 1.0
        g_eval = torch.zeros((4, 23), dtype=torch.float32)
        with torch.no_grad():
            p0 = float(model.evaluate(x_eval, g_eval)['bg_lo_logits'].softmax(-1)[:, target_bg_idx].mean())

        for _ in range(10):
            x = np.zeros((n, 9, QG_NY, QG_NX), np.float32)
            x[:, 0] = 0.5
            x[:, 6] = 1.0
            g = np.zeros((n, 23), np.float32)
            g[:, 14] = 0.1
            acts, lps, vals = [], [], []
            for i in range(n):
                o = model.act(x[i], g[i], deterministic=False)
                acts.append(o['actions'])
                lps.append(float(o['log_prob']))
                vals.append(float(o['value']))
            acts_arr = np.asarray(acts, np.int64)
            # Reward strictly favors bg_lo == +6
            rew = np.where(acts_arr[:, 1] == target_bg_idx, 3.0, -0.5).astype(np.float32)
            rew += rng.normal(0.0, 0.05, size=n).astype(np.float32)
            done = np.zeros(n, dtype=bool)
            done[7::8] = True
            batch = {
                'x': x,
                'g': g,
                'actions': acts_arr,
                'log_prob': np.asarray(lps, np.float32),
                'value': np.asarray(vals, np.float32),
                'reward': rew,
                'done': done,
                'aux_target': np.full((n, QG_NY, QG_NX), 0.5, np.float32),
                'aux_weight': np.ones((n, QG_NY, QG_NX), np.float32),
            }
            learner.update(batch)

        with torch.no_grad():
            p1 = float(model.evaluate(x_eval, g_eval)['bg_lo_logits'].softmax(-1)[:, target_bg_idx].mean())
        self.assertGreater(p1, p0 + 0.05)

    def test_sac_noise_robust_contextual_learning_without_kl_explosion(self):
        """Under realistic noisy VVenC GOP rewards with causal Phi shaping, SAC learns contextually without KL explosion."""
        torch.manual_seed(20261120)
        rng = np.random.default_rng(20261120)
        model = ActorCritic(D8_SAC_STATE)
        learner = FactorizedDiscreteSAC(model, resolve_ppo_config(D8_SAC_STATE))
        target_bg6 = D8_BG_LO_BINS.index(6)

        with torch.no_grad():
            x_probe = torch.zeros((4, 9, QG_NY, QG_NX), dtype=torch.float32)
            x_probe[:, 0] = 0.6
            x_probe[:, 6] = 1.0
            g_lo = torch.zeros((4, 23), dtype=torch.float32)
            g_lo[:, 0] = -0.88
            g_lo[:, 14] = 0.1
            g_lo[:, 20] = 0.6
            g_hi = torch.zeros((4, 23), dtype=torch.float32)
            g_hi[:, 0] = 0.51
            g_hi[:, 14] = 0.1
            g_hi[:, 20] = 0.6
            init_bg6 = float(model.evaluate(x_probe, g_lo)['bg_lo_logits'].softmax(-1)[:, target_bg6].mean())

        n = 64
        last_stats = None
        for _ in range(20):
            x = np.zeros((n, 9, QG_NY, QG_NX), np.float32)
            x[:, 0] = rng.uniform(0.0, 1.0, (n, QG_NY, QG_NX))
            x[:, 6] = 1.0
            g = rng.uniform(-0.4, 0.4, (n, 23)).astype(np.float32)
            for clip_idx in range(8):
                g[clip_idx * 8:(clip_idx + 1) * 8, 0] = rng.choice([-0.88, -0.41, 0.0, 0.29, 0.51])
            g[:, 6] = 0.0
            g[:, 7] = 1.0
            g[:, 8] = 1.0
            g[:, 9] = 0.0
            g[:, 10] = 0.0
            g[:, 14] = 0.1
            pres = np.zeros(n, np.float32)
            for clip_idx in range(8):
                p_cur = 0.0
                for step_i in range(8):
                    pres[clip_idx * 8 + step_i] = p_cur
                    p_cur = np.clip(p_cur + rng.normal(0.0, 0.02), -0.05, 0.10)
            g[:, 18] = pres
            done = np.zeros(n, dtype=bool)
            done[7::8] = True
            phi = -BUDGET_VALUE_SCALE * 1.0 * np.maximum(pres, 0.0)
            next_phi = np.where(done, 0.0, np.concatenate([phi[1:], [0.0]]))

            acts, lps, vals = [], [], []
            for i in range(n):
                o = model.act(x[i], g[i], deterministic=False)
                acts.append(o['actions'])
                lps.append(float(o['log_prob']))
                vals.append(float(o['value']))
            acts_arr = np.asarray(acts, np.int64)
            r_task = np.where((g[:, 0] < -0.2) & (acts_arr[:, 1] == target_bg6), +0.60, 0.0) + rng.normal(0.0, 0.35, n)
            rew = (r_task + (next_phi - phi)).astype(np.float32)
            batch = {
                'x': x,
                'g': g,
                'actions': acts_arr,
                'log_prob': np.asarray(lps, np.float32),
                'value': np.asarray(vals, np.float32),
                'reward': rew,
                'done': done,
                'aux_target': np.full((n, QG_NY, QG_NX), 0.5, np.float32),
                'aux_weight': np.ones((n, QG_NY, QG_NX), np.float32),
            }
            last_stats = learner.update(batch)

        with torch.no_grad():
            out_lo = model.evaluate(x_probe, g_lo)
            out_hi = model.evaluate(x_probe, g_hi)
            final_bg6_lo = float(out_lo['bg_lo_logits'].softmax(-1)[:, target_bg6].mean())
            final_bg6_hi = float(out_hi['bg_lo_logits'].softmax(-1)[:, target_bg6].mean())
            final_pbg_on = float(out_lo['pbg_hi_logits'].softmax(-1)[:, 1].mean())
        self.assertLess(last_stats['q_loss'], 1.0)
        self.assertLess(last_stats['kl_to_init'], 0.35)
        self.assertGreater(final_pbg_on, 0.55)
        self.assertGreater(final_bg6_lo, init_bg6 + 0.05)
        self.assertGreater(final_bg6_lo, final_bg6_hi)


if __name__ == '__main__':
    unittest.main(verbosity=2)
