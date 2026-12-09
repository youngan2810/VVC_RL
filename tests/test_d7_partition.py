"""Unit contracts for D7 Joint QP + QTMT Partition hook and YUV QG64 ImportanceNetV2."""
from pathlib import Path
import tempfile, unittest
import numpy as np
import torch

from vvcrl.config import (
    W, H, FB, CTU, QG_NY, QG_NX, QG_N, D51B_STATE, D7_STATE, D51_ROI_BINS, D51_BG_BINS, D51_GAMMA_BINS,
    D7_PBG_BINS, D7_PROI_BINS, digest, resolve_ppo_config, resolve_reward_config,
)
from vvcrl.controls import qg64_partition_modes, qg64_ortho_action
from vvcrl.importance import (
    ImportanceNetV2QG64, IMPORTANCE_V2_QG64_SCHEMA,
    downsample_yuv_pair, luma_local_activity_qg64, save_importance, load_importance,
)
from vvcrl.model import ActorCritic, model_hash
from vvcrl.ppo import PPO, residual_mechanics_ok
from vvcrl.state import StateBuilder


class TestD7PartitionAndImportanceV2QG64(unittest.TestCase):
    def test_partition_modes_guard_band_and_zero_conflict(self):
        p = np.zeros((QG_NY, QG_NX), np.float32)
        p[0, 0] = 0.05  # pure BG (< 0.25)
        p[1, 1] = 0.24  # pure BG (< 0.25)
        p[2, 2] = 0.30  # Guard Band [0.25, 0.35) -> MUST stay 0!
        p[3, 3] = 0.35  # car ROI (>= 0.35)
        p[4, 7] = 0.92  # car ROI (>= 0.35)

        # No-op produces exact all zeros
        m0 = qg64_partition_modes(p, p_bg=0, p_roi=0)
        self.assertTrue((m0 == 0).all())
        self.assertEqual(m0.shape, (QG_N,))

        # Two-sided joint mode: BG gets +p_bg, Guard Band stays 0, ROI gets -p_roi
        m = qg64_partition_modes(p, p_bg=2, p_roi=2, gamma=1.0).reshape(QG_NY, QG_NX)
        self.assertEqual(int(m[0, 0]), 2)
        self.assertEqual(int(m[1, 1]), 2)
        self.assertEqual(int(m[2, 2]), 0)   # Guard Band NEVER pruned and NEVER unlocked!
        self.assertEqual(int(m[3, 3]), -2)  # ROI unlocked!
        self.assertEqual(int(m[4, 7]), -2)  # ROI unlocked!
        # Verify strict sign separation: no cell with p >= 0.25 is ever pruned (>0)
        self.assertTrue((m[p >= 0.25] <= 0).all())
        # Verify strict sign separation: no cell with p < 0.35 is ever ROI-unlocked (<0)
        self.assertTrue((m[p < 0.35] >= 0).all())

        # Shared gamma coupling: gamma=0.5 expands protection (p=0.10 -> p_eff=0.316 enters Guard Band!)
        p_border = np.full((QG_NY, QG_NX), 0.10, np.float32)
        m_g10 = qg64_partition_modes(p_border, p_bg=3, p_roi=1, gamma=1.0)
        m_g05 = qg64_partition_modes(p_border, p_bg=3, p_roi=1, gamma=0.5)
        self.assertTrue((m_g10 == 3).all())
        self.assertTrue((m_g05 == 0).all())

        # Invalid levels rejected
        with self.assertRaises(ValueError):
            qg64_partition_modes(p, p_bg=4, p_roi=0)
        with self.assertRaises(ValueError):
            qg64_partition_modes(p, p_bg=0, p_roi=3)

    def test_importance_net_v2_qg64_zero_domain_shift_and_roundtrip(self):
        rng = np.random.default_rng(77)
        raw_cur = rng.integers(16, 235, FB, dtype=np.uint8)
        raw_prev = rng.integers(16, 235, FB, dtype=np.uint8)
        y_prev = raw_prev[:W * H]
        act_qg = luma_local_activity_qg64(raw_cur[:W * H])
        self.assertEqual(act_qg.shape, (QG_NY, QG_NX))
        img4 = downsample_yuv_pair(raw_cur, y_prev)
        self.assertEqual(img4.shape, (4, 80, 120))

        torch.manual_seed(19)
        imp = ImportanceNetV2QG64().eval()
        with torch.inference_mode():
            p_train = torch.sigmoid(imp(torch.from_numpy(img4[None]), torch.from_numpy(act_qg[None, None]))).squeeze().numpy()
        p_infer = imp.predict_yuv(raw_cur, y_prev, act_qg)
        self.assertEqual(p_infer.shape, (QG_NY, QG_NX))
        np.testing.assert_allclose(p_train, p_infer, atol=1e-6, rtol=0.0)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'importance_v2_qg64.pt'
            save_importance(p, imp, {'dataset_mode': 'full'})
            loaded, ident = load_importance(p, expected_sha256=digest(p), device='cpu')
            self.assertIsInstance(loaded, ImportanceNetV2QG64)
            self.assertEqual(ident['schema'], IMPORTANCE_V2_QG64_SCHEMA)
            np.testing.assert_allclose(p_infer, loaded.predict_yuv(raw_cur, y_prev, act_qg), atol=1e-6, rtol=0.0)

    def test_d7_actor_critic_5head_warmstart_and_guard_band(self):
        torch.manual_seed(42)
        model = ActorCritic(D7_STATE)
        ap, cp = model.actor_parameters(), model.critic_parameters()
        self.assertFalse(set(map(id, ap)) & set(map(id, cp)))
        self.assertEqual(set(map(id, ap + cp)), set(map(id, model.parameters())))

        # Construct 2 frames: index 0 = T0 ref (lo), index 1 = T4 non-ref (hi)
        x = torch.zeros((2, 9, QG_NY, QG_NX), dtype=torch.float32)
        x[:, 0, 0:2, :] = 0.05   # pure BG (< 0.25)
        x[:, 0, 2, :] = 0.30     # Guard Band [0.25, 0.35)
        x[:, 0, 3:5, :] = 0.85   # car ROI (>= 0.35)
        x[:, 6, :, :] = 1.0      # area
        g = torch.zeros((2, 23), dtype=torch.float32)
        g[0, 6] = 0.0 / 7.0; g[0, 7] = 1.0  # T0 ref -> lo
        g[1, 6] = 4.0 / 7.0; g[1, 7] = 0.0  # T4 leaf -> hi

        out = model.evaluate(x, g, deterministic=True)
        act = out['actions'].numpy()
        self.assertEqual(act.shape, (2, 5))
        # Verify D7.1 defaults vs untouched D5.1b defaults
        self.assertAlmostEqual(resolve_reward_config(D7_STATE).rate_save_coef, 0.08)
        self.assertAlmostEqual(resolve_ppo_config(D7_STATE).learning_rate, 1.5e-4)
        self.assertAlmostEqual(resolve_reward_config(D51B_STATE).rate_save_coef, 0.025)
        self.assertAlmostEqual(resolve_ppo_config(D51B_STATE).learning_rate, 3e-4)

        # Verify D7.1 temporal warm-start:
        # lo (T0..2 ref): d_roi=-3, d_bg=5, gamma=1.0, p_bg=0, p_roi=1
        self.assertEqual(D51_ROI_BINS[act[0, 0]], -3)
        self.assertEqual(D51_BG_BINS[act[0, 1]], 5)
        self.assertEqual(D51_GAMMA_BINS[act[0, 2]], 1.0)
        self.assertEqual(D7_PBG_BINS[act[0, 3]], 0)
        self.assertEqual(D7_PROI_BINS[act[0, 4]], 1)
        # hi (T3..5 leaf): d_roi=0, d_bg=6, gamma=1.0, p_bg=2, p_roi=0
        self.assertEqual(D51_ROI_BINS[act[1, 0]], 0)
        self.assertEqual(D51_BG_BINS[act[1, 1]], 6)
        self.assertEqual(D51_GAMMA_BINS[act[1, 2]], 1.0)
        self.assertEqual(D7_PBG_BINS[act[1, 3]], 2)
        self.assertEqual(D7_PROI_BINS[act[1, 4]], 0)

        # Verify exact match between ActorCritic part_modes and controls.qg64_partition_modes
        for i in range(2):
            expected_pm = qg64_partition_modes(
                x[i, 0].numpy(),
                p_bg=D7_PBG_BINS[act[i, 3]],
                p_roi=D7_PROI_BINS[act[i, 4]],
                gamma=D51_GAMMA_BINS[act[i, 2]],
            )
            np.testing.assert_array_equal(out['part_modes'][i].numpy(), expected_pm)
            pm2d = out['part_modes'][i].numpy().reshape(QG_NY, QG_NX)
            # Guard band row 2 MUST stay 0; ROI rows 3..4 MUST be <= 0; BG rows 0..1 MUST be >= 0
            self.assertTrue((pm2d[2, :] == 0).all())
            self.assertTrue((pm2d[3:5, :] <= 0).all())
            self.assertTrue((pm2d[0:2, :] >= 0).all())

        # Exact log_prob and value replay
        rep = model.evaluate(x, g, actions=out['actions'])
        self.assertLess(float((rep['log_prob'] - out['log_prob']).detach().abs().max()), 1e-6)
        self.assertLess(float((rep['value'] - out['value']).detach().abs().max()), 1e-6)
        with self.assertRaises(ValueError):
            model.evaluate(x, g, actions=torch.zeros((2, 3), dtype=torch.long))

    def test_d7_ppo_update_and_all_5_heads_receive_gradients(self):
        torch.manual_seed(123)
        rng = np.random.default_rng(123)
        model = ActorCritic(D7_STATE)
        ppo_cfg = resolve_ppo_config(D7_STATE)
        ppo = PPO(model, ppo_cfg)
        n = 128
        x = np.zeros((n, 9, QG_NY, QG_NX), np.float32)
        x[:, 0] = rng.uniform(0.0, 1.0, (n, QG_NY, QG_NX)).astype(np.float32)
        x[:, 6] = 1.0
        g = rng.uniform(-0.2, 0.2, (n, 23)).astype(np.float32)
        # Mix of T0..2 ref (every 8th frame) and T3..5 non-ref frames
        g[:, 6] = 4.0 / 7.0; g[:, 7] = 0.0
        g[::8, 6] = 0.0; g[::8, 7] = 1.0
        g[:, 14] = 0.1; g[:, 18] = 0.0

        actions, logp, vals = [], [], []
        for i in range(n):
            o = model.act(x[i], g[i], deterministic=False)
            actions.append(o['actions']); logp.append(float(o['log_prob'])); vals.append(float(o['value']))
        done = np.zeros(n, dtype=bool); done[63] = True; done[127] = True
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
        self.assertEqual(set(hb.keys()), {'roi', 'bg', 'gamma', 'p_bg', 'p_roi'})

    def test_d7_state_builder_with_importance_v2(self):
        rng = np.random.default_rng(9)
        imp = ImportanceNetV2QG64().eval()
        rc = resolve_reward_config(D7_STATE)
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / 'clip32.yuv'
            src.write_bytes(rng.integers(16, 235, 32 * FB, dtype=np.uint8).tobytes())
            sb = StateBuilder(src, [np.empty((0, 5), np.float32)] * 32, 32, 120, 1.0,
                              state_version=D7_STATE, reward_config=rc, importance_model=imp)
            try:
                ev = {
                    'schema': 'vvc-rl-online/1', 'k': 0, 'poc': 0, 'bits_before': 0,
                    'width': W, 'height': H, 'ctu': CTU, 'slice_qp': 34,
                    'temporal_layer': 0, 'reference': True, 'slice_type': 2,
                    'qp': [34.0] * 12, 'activity': [50.0] * 12,
                }
                x, g = sb.build(ev)
                self.assertEqual(x.shape, (9, QG_NY, QG_NX))
                self.assertEqual(g.shape, (23,))
                self.assertTrue(np.isfinite(x).all() and np.isfinite(g).all())
            finally:
                sb.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
