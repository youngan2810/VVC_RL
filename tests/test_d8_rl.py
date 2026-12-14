"""Unit and mechanics contracts for D8 Per-GOP Joint 3-Action RL (QP + Partition + In-Loop Filter)."""
from dataclasses import asdict
from pathlib import Path
import tempfile, unittest
import numpy as np
import torch

from vvcrl.config import (
    W, H, FB, QG_NY, QG_NX, QG_N, Profile,
    D51B_STATE, D7_STATE, D8_STATE, D51_REWARD, D51B_REWARD,
    D8_ROI_LO_BINS, D8_BG_LO_BINS, D8_BG_HI_BINS,
    D8_PROI_LO_BINS, D8_PBG_HI_BINS, D8_FILT_BINS,
    D8_MLP_RESIDUAL_SCALE, D8_SKIP_LR_MULT, D8_MLP_LR_MULT, D8_MLP_WEIGHT_DECAY,
    is_d8, is_pergop, transitions_per_episode,
    resolve_ppo_config, resolve_reward_config,
)
from vvcrl.controls import qg64_ortho_action, qg64_partition_modes, d71_base_controls, d8_filter_dict, d8_frame_controls
from vvcrl.model import ActorCritic, model_hash
from vvcrl.ppo import PPO, residual_mechanics_ok
from vvcrl.reward import RatePrices
from vvcrl.train import save_checkpoint, load_checkpoint


class TestD8PerGopThreeActionRL(unittest.TestCase):
    def test_d8_config_and_helpers_isolated_from_d51b_and_d71(self):
        self.assertTrue(is_d8(D8_STATE))
        self.assertTrue(is_pergop(D8_STATE))
        self.assertFalse(is_d8(D7_STATE))
        self.assertFalse(is_pergop(D7_STATE))
        self.assertEqual(transitions_per_episode(D8_STATE, Profile(frames=256)), 8)
        self.assertEqual(transitions_per_episode(D8_STATE, {'frames': 64, 'gop': 32}), 2)
        self.assertEqual(transitions_per_episode(D7_STATE, Profile(frames=256)), 256)

        ppo8 = resolve_ppo_config(D8_STATE)
        rew8 = resolve_reward_config(D8_STATE)
        self.assertEqual(rew8.version, D51_REWARD)
        self.assertFalse(rew8.relative_train_cap)
        self.assertAlmostEqual(rew8.rate_save_coef, 0.08)
        self.assertEqual(ppo8.minibatch, 32)
        self.assertEqual(ppo8.epochs, 6)
        self.assertAlmostEqual(ppo8.gae_lambda, 0.95)
        self.assertAlmostEqual(ppo8.entropy_coef, 0.005)
        self.assertAlmostEqual(ppo8.target_kl, 0.03)

        # Prior locked baselines stay bit-exact unchanged
        self.assertEqual(resolve_reward_config(D51B_STATE).version, D51B_REWARD)
        self.assertAlmostEqual(resolve_reward_config(D51B_STATE).rate_save_coef, 0.025)
        self.assertEqual(resolve_reward_config(D7_STATE).version, D51B_REWARD)
        self.assertAlmostEqual(resolve_ppo_config(D7_STATE).learning_rate, 1.5e-4)

    def test_d8_frame_controls_reproduce_probe_oracle_configs_exact(self):
        p = np.zeros((QG_NY, QG_NX), np.float32)
        p[0:2, :] = 0.05   # pure BG (< 0.25)
        p[2, :]   = 0.30   # Guard Band [0.25, 0.35) -> MUST stay 0!
        p[3:5, :] = 0.85   # car ROI (>= 0.35)

        # Indices for D7.1 QP+Partition (-3, 5, 6, 1, 2) + filter pair (f_lo, f_hi)
        def _idx(f_lo, f_hi):
            return [
                D8_ROI_LO_BINS.index(-3),
                D8_BG_LO_BINS.index(5),
                D8_BG_HI_BINS.index(6),
                D8_PROI_LO_BINS.index(1),
                D8_PBG_HI_BINS.index(2),
                D8_FILT_BINS.index(f_lo),
                D8_FILT_BINS.index(f_hi),
            ]

        # Test all temporal tiers: T0(ref), T1(ref), T2(ref), T3(non-ref)
        for tl, ref in ((0, True), (1, True), (2, True), (3, False), (5, False)):
            exp_d, exp_pm = d71_base_controls(p, tl, ref)
            # f12_alf_off_t0_on = (filt_lo=0, filt_hi=1): T0 keeps ALF ON, T1..T5 turn ALF OFF
            d, pm, fa = d8_frame_controls(_idx(0, 1), p, tl, ref)
            np.testing.assert_array_equal(d, exp_d)
            np.testing.assert_array_equal(pm, exp_pm)
            pm2d = pm.reshape(QG_NY, QG_NX)
            self.assertTrue((pm2d[2, :] == 0).all())  # Guard band never touched
            if tl == 0:
                self.assertEqual(fa, {'alf_disable': 0, 'sao_mode': 0})
            else:
                self.assertEqual(fa, {'alf_disable': 1, 'sao_mode': 0})

            # f16_alf_off_sao_off_all = (2, 2)
            _, _, fa16 = d8_frame_controls(_idx(2, 2), p, tl, ref)
            self.assertEqual(fa16, {'alf_disable': 1, 'sao_mode': 2})

        with self.assertRaises(ValueError):
            d8_filter_dict(3)
        with self.assertRaises(ValueError):
            d8_frame_controls([0, 0, 0], p, 0, True)

    def test_d8_actor_critic_7head_warmstart_bounded_mlp_and_replay(self):
        torch.manual_seed(42)
        model = ActorCritic(D8_STATE)
        ap, cp = model.actor_parameters(), model.critic_parameters()
        self.assertFalse(set(map(id, ap)) & set(map(id, cp)))
        self.assertEqual(set(map(id, ap + cp)), set(map(id, model.parameters())))
        skip_p, mlp_p = model.d8_actor_param_groups()
        self.assertFalse(set(map(id, skip_p)) & set(map(id, mlp_p)))
        self.assertEqual(set(map(id, skip_p + mlp_p)), set(map(id, ap)))

        x = torch.zeros((4, 9, QG_NY, QG_NX), dtype=torch.float32)
        x[:, 0, 0:2, :] = 0.05
        x[:, 0, 2, :]   = 0.30
        x[:, 0, 3:5, :] = 0.85
        x[:, 6, :, :]   = 1.0
        g = torch.randn((4, 23), dtype=torch.float32) * 0.1
        # Simulate GOP-start frames (TL=0, ref=1, slice_type=2)
        g[:, 6] = 0.0; g[:, 7] = 1.0; g[:, 8] = 1.0; g[:, 9] = 0.0; g[:, 10] = 0.0

        out = model.evaluate(x, g, deterministic=True)
        act = out['actions'].numpy()
        self.assertEqual(act.shape, (4, 7))
        # Warm-start argmax equals D7.1 + f12_alf_off_t0_on on all rows
        for row in act:
            self.assertEqual(D8_ROI_LO_BINS[row[0]], -3)
            self.assertEqual(D8_BG_LO_BINS[row[1]], 5)
            self.assertEqual(D8_BG_HI_BINS[row[2]], 6)
            self.assertEqual(D8_PROI_LO_BINS[row[3]], 1)
            self.assertEqual(D8_PBG_HI_BINS[row[4]], 2)
            self.assertEqual(D8_FILT_BINS[row[5]], 0)
            self.assertEqual(D8_FILT_BINS[row[6]], 1)

        # Replay exact log_prob and value
        rep = model.evaluate(x, g, actions=out['actions'])
        self.assertLess(float((rep['log_prob'] - out['log_prob']).detach().abs().max()), 1e-6)
        self.assertLess(float((rep['value'] - out['value']).detach().abs().max()), 1e-6)
        with self.assertRaises(ValueError):
            model.evaluate(x, g, actions=torch.zeros((4, 5), dtype=torch.long))

        # Bounded MLP residual invariant: |logits - skip(s_ctrl)| <= D8_MLP_RESIDUAL_SCALE
        # Even if MLP head weights are scaled 100x, MLP alone cannot flip warm-start argmax
        # for bg_lo, proi_lo, pbg_hi, filt_lo, filt_hi.
        with torch.no_grad():
            s_ctrl = torch.stack([
                torch.ones_like(g[:, 0]),
                g[:, 0],
                ((g[:, 5] - 0.50) * 4.0).clamp(-3.0, 3.0),
                (g[:, 18] * 4.0).clamp(-2.0, 2.0),
                g[:, 19].clamp(-1.0, 1.0),
                ((g[:, 20] - 0.25) * 3.0).clamp(-2.0, 2.0),
                ((g[:, 22] - 0.30) * 3.0).clamp(-2.0, 2.0),
            ], dim=1)
            for name, _, _, _ in model._d8_head_specs:
                skip_lg = getattr(model, f'd8_skip_{name}')(s_ctrl)
                diff = (out[f'{name}_logits'] - skip_lg).abs().max().item()
                self.assertLessEqual(diff, D8_MLP_RESIDUAL_SCALE + 1e-6)

            for name, _, _, _ in model._d8_head_specs:
                head = getattr(model, f'd8_{name}_head')
                head.weight.mul_(100.0)
                head.bias.add_(torch.linspace(-10.0, 10.0, head.bias.numel()))
            # Zero context slopes on skip so only intercept + scaled MLP act
            for name, _, _, _ in model._d8_head_specs:
                getattr(model, f'd8_skip_{name}').weight[:, 1:].zero_()
            extreme_out = model.evaluate(x, g, deterministic=True)
            for name, _, _, _ in model._d8_head_specs:
                skip_lg = getattr(model, f'd8_skip_{name}')(s_ctrl)
                diff = (extreme_out[f'{name}_logits'] - skip_lg).abs().max().item()
                self.assertLessEqual(diff, D8_MLP_RESIDUAL_SCALE + 1e-6)
            ext_act = extreme_out['actions'].numpy()
            for row in ext_act:
                self.assertEqual(D8_BG_LO_BINS[row[1]], 5)
                self.assertEqual(D8_PROI_LO_BINS[row[3]], 1)
                self.assertEqual(D8_PBG_HI_BINS[row[4]], 2)
                self.assertEqual(D8_FILT_BINS[row[5]], 0)
                self.assertEqual(D8_FILT_BINS[row[6]], 1)

    def test_d8_ppo_update_and_checkpoint_roundtrip(self):
        torch.manual_seed(123)
        rng = np.random.default_rng(123)
        model = ActorCritic(D8_STATE)
        ppo_cfg = resolve_ppo_config(D8_STATE)
        ppo = PPO(model, ppo_cfg)
        self.assertIsInstance(ppo.optimizer, torch.optim.AdamW)
        pg_by_name = {pg['name']: pg for pg in ppo.optimizer.param_groups}
        self.assertEqual(set(pg_by_name.keys()), {'actor_skip', 'actor_mlp', 'critic'})
        self.assertAlmostEqual(pg_by_name['actor_skip']['lr'], ppo_cfg.learning_rate * D8_SKIP_LR_MULT)
        self.assertAlmostEqual(pg_by_name['actor_skip']['weight_decay'], 0.0)
        self.assertAlmostEqual(pg_by_name['actor_mlp']['lr'], ppo_cfg.learning_rate * D8_MLP_LR_MULT)
        self.assertAlmostEqual(pg_by_name['actor_mlp']['weight_decay'], D8_MLP_WEIGHT_DECAY)
        self.assertAlmostEqual(pg_by_name['critic']['lr'], ppo_cfg.learning_rate)
        self.assertAlmostEqual(pg_by_name['critic']['weight_decay'], 0.0)

        # Test both small preflight batch (16 transitions = 2 clips) and full 64-transition batch (8 clips)
        for n in (16, 64):
            x = np.zeros((n, 9, QG_NY, QG_NX), np.float32)
            x[:, 0] = rng.uniform(0.0, 1.0, (n, QG_NY, QG_NX)).astype(np.float32)
            x[:, 6] = 1.0
            g = rng.uniform(-0.3, 0.3, (n, 23)).astype(np.float32)
            g[:, 6] = 0.0; g[:, 7] = 1.0; g[:, 8] = 1.0; g[:, 9] = 0.0; g[:, 10] = 0.0
            g[:, 14] = 0.1; g[:, 18] = rng.uniform(-0.1, 0.1, n).astype(np.float32)

            actions, logp, vals = [], [], []
            for i in range(n):
                o = model.act(x[i], g[i], deterministic=False)
                actions.append(o['actions']); logp.append(float(o['log_prob'])); vals.append(float(o['value']))
            done = np.zeros(n, dtype=bool)
            done[7::8] = True
            rewards = rng.normal(0.0, 1.0, n).astype(np.float32)
            batch = {
                'x': x, 'g': g, 'actions': np.asarray(actions, np.int64),
                'log_prob': np.asarray(logp, np.float32), 'value': np.asarray(vals, np.float32),
                'reward': rewards, 'done': done,
                'aux_target': rng.uniform(0.0, 1.0, (n, QG_NY, QG_NX)).astype(np.float32),
                'aux_weight': np.ones((n, QG_NY, QG_NX), np.float32),
            }
            before = model_hash(model)
            stats = ppo.update(batch)
            self.assertNotEqual(model_hash(model), before)
            self.assertLessEqual(stats['replay_logprob_error'], 2e-5)
            self.assertLessEqual(stats['replay_value_error'], 2e-5)
            self.assertTrue(residual_mechanics_ok(model, stats))
            hb = stats['learning_diagnostics']['head_behavior_before_update']
            self.assertEqual(set(hb.keys()), {'roi_lo', 'bg_lo', 'bg_hi', 'proi_lo', 'pbg_hi', 'filt_lo', 'filt_hi'})

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / 'd8.pt'
            prices = RatePrices()
            bind = {'source': 'test_d8', 'state_version': D8_STATE, 'ppo': asdict(ppo.config)}
            save_checkpoint(ckpt, model, ppo, prices, 1, 8, bind, None, 20261120)
            restored = ActorCritic(D8_STATE)
            restored_ppo = PPO(restored, ppo_cfg)
            loaded = load_checkpoint(ckpt, restored, restored_ppo, bind)
            self.assertEqual(loaded['episodes'], 8)
            self.assertEqual(model_hash(model), model_hash(restored))


if __name__ == '__main__':
    unittest.main(verbosity=2)
