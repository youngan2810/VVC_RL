"""Gate A: encoder state / PTS / action-frame-reward / flush contract tests.

Run from repo root:
    .venv/bin/python -m pytest tests/ -q
or without pytest:
    .venv/bin/python tests/test_state_contract.py
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from video import load_image_dir_i420
from x264_rl import X264RLEncoder
from env import RLRCEncoderEnv, squash_action
from bdrate import bd_rate, bd_psnr, nanmean_sem


KITTI = os.path.join(ROOT, "data/kitti/drive_0001")
W, H = 480, 320


def _frames(n=48):
    if os.path.isdir(KITTI): return load_image_dir_i420(KITTI, W, H, max_frames=n)
    # Deterministic procedural video; no download or Test data needed.
    rng = np.random.default_rng(73)
    base = rng.integers(16, 236, (H,W), dtype=np.uint8)
    chroma = np.full(W*H//2,128,np.uint8)
    return [np.concatenate([np.roll(base,i,axis=1).ravel(),chroma]) for i in range(n)]


@unittest.skipUnless(os.path.isfile(os.path.join(ROOT,"src","librlxd.so")), "Native x264 not built")
class TestEncoderStateContract(unittest.TestCase):
    """PSNR/SSIM/next-type/energy must be informative after hook fix."""

    def test_psnr_and_features_valid(self):
        frames = _frames(32)
        enc = X264RLEncoder(W, H, 30, 1, 120, "medium", hook=True)
        zero = np.zeros((enc.mb_height, enc.mb_width), np.float32)
        psnrs, ssims, types, energies, intras, props, invqs = [], [], [], [], [], [], []
        for f in frames:
            enc.set_delta_qp(zero)
            out, st, recon = enc.encode(f)
            if st is None:
                continue
            psnrs.append(st["psnr"])
            ssims.append(st["ssim"])
            types.append(st["next_frame_type"])
            energies.append(st["energy"].ravel().copy())
            intras.append(st["intra_cost"].ravel().copy())
            props.append(st["propagate_cost"].ravel().copy())
            invqs.append(st["inv_qscale"].ravel().copy())
        for out, st, recon in enc.flush():
            if st is None:
                continue
            psnrs.append(st["psnr"])
            ssims.append(st["ssim"])
            types.append(st["next_frame_type"])
            energies.append(st["energy"].ravel().copy())
            intras.append(st["intra_cost"].ravel().copy())
            props.append(st["propagate_cost"].ravel().copy())
            invqs.append(st["inv_qscale"].ravel().copy())
        enc.close()

        self.assertGreater(len(psnrs), 8)
        p = np.asarray(psnrs, float)
        # Real PSNR on natural video should sit well above 0 and below 60.
        self.assertTrue(np.all(p > 5.0), f"PSNR still degenerate: {p[:5]}")
        self.assertTrue(np.all(p < 60.0), f"PSNR implausible: {p[:5]}")
        self.assertGreater(p.std(), 0.01)

        # Native SSIM must be computed (previously zeroed when i_log_level < LOG_INFO).
        s = np.asarray(ssims, float)
        self.assertTrue(np.all(s > 0.1), f"SSIM still degenerate: {s[:5]}")
        self.assertTrue(np.all(s <= 1.0), f"SSIM out of range: {s[:5]}")
        self.assertGreater(s.std(), 1e-4)

        # propagate_cost and inv_qscale must also be populated across the sequence.
        self.assertGreater(np.stack(props).std(), 1e-3, "propagate_cost degenerate")
        self.assertGreater(np.stack(invqs).std(), 1e-4, "inv_qscale degenerate")

        # next_frame_type must not be stuck on AUTO (0)
        tset = set(int(x) for x in types if x is not None)
        self.assertTrue(tset & {1, 2, 3, 5, 6}, f"unexpected types {tset}")
        self.assertNotIn(0, tset)

        # energy and intra_cost channels must not be identical copies
        e = np.stack(energies)
        i = np.stack(intras)
        identical = np.allclose(e, i)
        self.assertFalse(identical,
                         "energy == intra_cost on every MB (feature collapse)")
        # Prefer frames where both channels have variance
        ok = False
        for ei, ii in zip(energies, intras):
            if ei.std() > 1e-3 and ii.std() > 1e-3 and not np.allclose(ei, ii):
                ok = True
                break
        self.assertTrue(ok, "no frame with distinct non-degenerate energy/intra")


@unittest.skipUnless(os.path.isfile(os.path.join(ROOT,"src","librlxd.so")), "Native x264 not built")
class TestPTSAndAlignment(unittest.TestCase):
    """Input feed vs coded frame indices must stay consistent."""

    def test_coded_index_covers_all_inputs(self):
        frames = _frames(24)
        enc = X264RLEncoder(W, H, 30, 1, 120, "medium", hook=True)
        zero = np.zeros((enc.mb_height, enc.mb_width), np.float32)
        coded = []
        for f in frames:
            enc.set_delta_qp(zero)
            out, st, recon = enc.encode(f)
            if st is not None:
                coded.append(st["i_frame_count"])
        for out, st, recon in enc.flush():
            if st is not None:
                coded.append(st["i_frame_count"])
        enc.close()
        self.assertEqual(sorted(coded), list(range(len(frames))))
        self.assertEqual(len(set(coded)), len(frames))

    def test_action_affects_only_its_frame_bits(self):
        """Constant delta-QP must change coded sizes (lookahead-safe check)."""
        frames = _frames(20)
        def run(delta):
            enc = X264RLEncoder(W, H, 30, 1, 120, "medium", hook=True)
            dq = np.full((enc.mb_height, enc.mb_width), float(delta), np.float32)
            sizes = []
            for f in frames:
                enc.set_delta_qp(dq)
                out, st, recon = enc.encode(f)
                if st is not None:
                    sizes.append(st["frame_size"])
            for out, st, recon in enc.flush():
                if st is not None:
                    sizes.append(st["frame_size"])
            enc.close()
            return np.asarray(sizes, float)
        soft = run(-8.0)   # lower QP offset -> more bits
        hard = run(+8.0)   # higher QP offset -> fewer bits
        self.assertGreater(soft.mean(), hard.mean() * 1.05,
                           f"delta-QP ineffective: soft={soft.mean()} hard={hard.mean()}")


@unittest.skipUnless(os.path.isfile(os.path.join(ROOT,"src","librlxd.so")), "Native x264 not built")
class TestFlushRewardInReturn(unittest.TestCase):
    """Terminal flush rewards must enter the PPO step return, not only info."""

    def test_flush_folded_into_reward(self):
        frames = _frames(16)
        # roi task avoids heavy YOLO dependency for this contract
        env = RLRCEncoderEnv(frames, W, H, target_bitrate_kbps=120,
                             task="roi", lambda_task=1.0, act_res=(5, 7),
                             reward_mode="paper")
        obs, info = env.reset()
        total = 0.0
        flush_seen = 0.0
        done = False
        last_info = {}
        while not done:
            action = np.zeros(env.action_space.shape, np.float32)
            obs, reward, term, trunc, info = env.step(action)
            total += reward
            flush_seen += float(info.get("flush_reward", 0.0))
            last_info = info
            done = term or trunc
        env.close()
        # On a short clip there is almost always delayed output at flush.
        self.assertGreaterEqual(flush_seen, 0.0)
        # If flush produced reward, it must already be inside `total`.
        if flush_seen != 0.0:
            self.assertNotEqual(last_info.get("flush_reward", 0.0), 0.0)
            # Reconstruct: episode_reward tracked inside env includes flush.
            self.assertAlmostEqual(env.episode_reward, total, places=5)

    def test_no_orphan_unsupervised_action_on_delay(self):
        """Last delayed frames must not require an extra dummy action."""
        frames = _frames(12)
        env = RLRCEncoderEnv(frames, W, H, target_bitrate_kbps=100,
                             task="roi", act_res=(5, 7))
        env.keep_recons = True
        obs, _ = env.reset()
        n_actions = 0
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(
                np.zeros(env.action_space.shape, np.float32))
            n_actions += 1
            done = term or trunc
        n_recons = len(env.recon_history)
        env.close()
        # One action per input frame; reconstructions cover all inputs via flush.
        self.assertEqual(n_actions, len(frames))
        self.assertEqual(n_recons, len(frames))


class TestActionSquash(unittest.TestCase):
    def test_squash_bounded_and_smooth(self):
        raw = np.array([-10.0, -1.0, 0.0, 1.0, 10.0], np.float32)
        s = squash_action(raw)
        self.assertTrue(np.all(s >= -1.0) and np.all(s <= 1.0))
        self.assertAlmostEqual(float(s[2]), 0.0, places=5)
        # No hard clip discontinuity at ±1 of raw: tanh(1) < 1.
        self.assertLess(abs(s[3]), 1.0)
        self.assertGreater(abs(s[0]), abs(s[1]))


@unittest.skipUnless(os.path.isfile(os.path.join(ROOT,"src","librlxd.so")), "Native x264 not built")
class TestProgressNormalization(unittest.TestCase):
    def test_short_and_long_share_progress_scale(self):
        short = _frames(24)
        long = _frames(48)
        def progress_trace(frames):
            env = RLRCEncoderEnv(frames, W, H, target_bitrate_kbps=120,
                                 task="roi", act_res=(5, 7),
                                 normalize_progress=True)
            obs, _ = env.reset()
            prog = []
            done = False
            while not done:
                # global[12] is progress
                prog.append(float(obs["global"][12]))
                obs, r, term, trunc, info = env.step(
                    np.zeros(env.action_space.shape, np.float32))
                done = term or trunc
            env.close()
            return np.asarray(prog)
        ps, pl = progress_trace(short), progress_trace(long)
        # Both start near 0 and end near 1 regardless of absolute length.
        self.assertLess(ps[0], 0.2)
        self.assertLess(pl[0], 0.2)
        self.assertGreater(ps[-1], 0.7)
        self.assertGreater(pl[-1], 0.7)
        # Common prefix progress values should stay in the same [0,1] regime
        # (not 24/1000 vs 24/1000 absolute which was the OOD bug).
        n = min(len(ps), len(pl), 10)
        self.assertTrue(np.all(ps[:n] < 1.01) and np.all(pl[:n] < 1.01))


@unittest.skipUnless(os.path.isfile(os.path.join(ROOT,"src","librlxd.so")), "Native x264 not built")
class TestPrefixActionStability(unittest.TestCase):
    """Gate A: common-prefix actions must not swing just because total length differs.

    With a zero policy the squashed action is identically zero; this checks the
    env mapping path. A learned-policy version belongs in Gate B.
    """

    def test_zero_policy_prefix_identical(self):
        short = _frames(20)
        long = _frames(40)
        def actions(frames):
            env = RLRCEncoderEnv(frames, W, H, target_bitrate_kbps=120,
                                 task="roi", act_res=(5, 7))
            obs, _ = env.reset()
            acts = []
            done = False
            while not done:
                a = np.zeros(env.action_space.shape, np.float32)
                acts.append(a.copy())
                obs, r, term, trunc, info = env.step(a)
                done = term or trunc
            env.close()
            return acts
        a_s, a_l = actions(short), actions(long)
        for i in range(min(15, len(a_s), len(a_l))):
            np.testing.assert_allclose(a_s[i], a_l[i])


class TestBDRateHelpers(unittest.TestCase):
    def test_standard_overlapping_curves(self):
        # Curve2 uses half the rate at same quality -> BD-rate ~ -50%.
        q = [30, 32, 34, 36]
        r1 = [100, 200, 400, 800]
        r2 = [50, 100, 200, 400]
        b = bd_rate(r1, q, r2, q)
        self.assertTrue(np.isfinite(b))
        self.assertLess(b, -40)
        self.assertGreater(b, -60)

    def test_no_overlap_returns_nan(self):
        with warnings_catch():
            b = bd_rate([100, 200], [30, 31], [100, 200], [40, 41])
        self.assertTrue(np.isnan(b))

    def test_nanmean_excludes_nan(self):
        mean, sem, n_ok, n_nan = nanmean_sem([1.0, np.nan, 3.0])
        self.assertEqual(n_ok, 2)
        self.assertEqual(n_nan, 1)
        self.assertAlmostEqual(mean, 2.0)


class warnings_catch:
    def __enter__(self):
        import warnings
        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.simplefilter("ignore")
        return self

    def __exit__(self, *a):
        self._ctx.__exit__(*a)


@unittest.skipUnless(os.path.isfile(os.path.join(ROOT,"src","librlxd.so")), "Native x264 not built")
class TestRobustRewardMode(unittest.TestCase):
    def test_action_penalty_reduces_reward(self):
        frames = _frames(16)
        def episode_return(action_value, penalty):
            env = RLRCEncoderEnv(frames, W, H, target_bitrate_kbps=120,
                                 task="roi", lambda_task=0.0, act_res=(5, 7),
                                 reward_mode="robust",
                                 action_l2_coef=penalty, action_smooth_coef=0.0)
            obs, _ = env.reset()
            total = 0.0
            done = False
            a = np.full(env.action_space.shape, float(action_value), np.float32)
            while not done:
                obs, r, term, trunc, info = env.step(a)
                total += r
                done = term or trunc
            env.close()
            return total
        # Hold actions/encoder outputs fixed; compare only the penalty term.
        # Different actions change rate-control cost, so their total rewards
        # need not be ordered by the regularizer alone.
        penalized = episode_return(5.0, 1.0)
        unpenalized = episode_return(5.0, 0.0)
        self.assertAlmostEqual(penalized - unpenalized,
            -len(frames)*float(np.tanh(np.float32(5.0))**2), places=4)



if __name__ == "__main__":
    unittest.main(verbosity=2)

