"""ctypes wrapper for the RL-RC-DoT x264 encoder library (librlxd.so)."""
import ctypes
import os
import numpy as np

_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "librlxd.so")


class RLXDStats(ctypes.Structure):
    _fields_ = [
        ("qp_current", ctypes.c_float),
        ("frame_type", ctypes.c_int),
        ("frame_size", ctypes.c_int),
        ("psnr", ctypes.c_float),
        ("ssim", ctypes.c_float),
        ("pct_i", ctypes.c_float),
        ("pct_p", ctypes.c_float),
        ("pct_skip", ctypes.c_float),
        ("pct_bits_mv", ctypes.c_float),
        ("pct_bits_coef", ctypes.c_float),
        ("i_frame_count", ctypes.c_int),
        ("next_frame_type", ctypes.c_int),
        ("next_qp", ctypes.c_float),
        ("next_complexity", ctypes.c_float),
        ("target_bitrate", ctypes.c_int),
        ("bitrate_error", ctypes.c_float),
        ("mb_width", ctypes.c_int),
        ("mb_height", ctypes.c_int),
        ("energy", ctypes.POINTER(ctypes.c_float)),
        ("intra_cost", ctypes.POINTER(ctypes.c_float)),
        ("propagate_cost", ctypes.POINTER(ctypes.c_float)),
        ("inv_qscale", ctypes.POINTER(ctypes.c_float)),
        ("qp_frame", ctypes.c_float),
        ("qp_map", ctypes.POINTER(ctypes.c_float)),
    ]


class X264RLEncoder:
    """Python wrapper around librlxd.so.

    Encodes I420 raw frames, exposes x264 encoder statistics, and accepts a
    per-frame delta-QP map (mb_height x mb_width) before each frame is coded.
    """

    def __init__(self, width, height, fps_num=30, fps_den=1,
                 bitrate_kbps=100, preset="medium", hook=True):
        """hook=True (default): the agent overwrites x264 per-MB QP offsets.
        hook=False: vanilla x264 with native AQ/MB-tree (true baseline)."""
        self._lib = ctypes.CDLL(_LIB_PATH)
        L = self._lib
        L.rlxd_open.restype = ctypes.c_void_p
        L.rlxd_open.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
        L.rlxd_encode.restype = ctypes.c_int
        L.rlxd_encode.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                  ctypes.c_void_p, ctypes.c_int,
                                  ctypes.POINTER(RLXDStats)]
        L.rlxd_flush.restype = ctypes.c_int
        L.rlxd_flush.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                 ctypes.c_int, ctypes.POINTER(RLXDStats)]
        L.rlxd_set_delta_qp.argtypes = [ctypes.c_void_p,
                                        ctypes.POINTER(ctypes.c_float)]
        L.rlxd_get_recon.restype = ctypes.c_int
        L.rlxd_get_recon.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.rlxd_close.argtypes = [ctypes.c_void_p]
        L.rlxd_set_hook_active.restype = None
        L.rlxd_set_hook_active.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.rlxd_mb_width.restype = ctypes.c_int
        L.rlxd_mb_width.argtypes = [ctypes.c_void_p]
        L.rlxd_mb_height.restype = ctypes.c_int
        L.rlxd_mb_height.argtypes = [ctypes.c_void_p]

        self._enc = L.rlxd_open(width, height, fps_num, fps_den,
                                bitrate_kbps, preset.encode())
        if not self._enc:
            raise RuntimeError("rlxd_open failed")
        L.rlxd_set_hook_active(self._enc, 1 if hook else 0)
        self.hook = hook
        self.width = width
        self.height = height
        self.mb_width = L.rlxd_mb_width(self._enc)
        self.mb_height = L.rlxd_mb_height(self._enc)
        self._stats = RLXDStats()
        self._frame_size = width * height * 3 // 2
        self._out_buf = ctypes.create_string_buffer(width * height * 3 + 65536)
        self._recon_buf = ctypes.create_string_buffer(self._frame_size)

    # ------------------------------------------------------------- utils
    def _read_stats(self, stats=None):
        s = self._stats if stats is None else stats
        n = s.mb_width * s.mb_height
        energy = np.ctypeslib.as_array(s.energy, shape=(n,)).copy()
        intra = np.ctypeslib.as_array(s.intra_cost, shape=(n,)).copy()
        propagate = np.ctypeslib.as_array(s.propagate_cost, shape=(n,)).copy()
        inv_q = np.ctypeslib.as_array(s.inv_qscale, shape=(n,)).copy()
        qp_map = np.ctypeslib.as_array(s.qp_map, shape=(n,)).copy()
        return {
            "qp_current": s.qp_current,
            "frame_type": s.frame_type,
            "frame_size": s.frame_size,
            "psnr": s.psnr,
            "ssim": s.ssim,
            "pct_i": s.pct_i,
            "pct_p": s.pct_p,
            "pct_skip": s.pct_skip,
            "pct_bits_mv": s.pct_bits_mv,
            "pct_bits_coef": s.pct_bits_coef,
            "i_frame_count": s.i_frame_count,
            "next_frame_type": s.next_frame_type,
            "next_qp": s.next_qp,
            "next_complexity": s.next_complexity,
            "target_bitrate": s.target_bitrate,
            "bitrate_error": s.bitrate_error,
            "energy": energy.reshape(s.mb_height, s.mb_width),
            "intra_cost": intra.reshape(s.mb_height, s.mb_width),
            "propagate_cost": propagate.reshape(s.mb_height, s.mb_width),
            "inv_qscale": inv_q.reshape(s.mb_height, s.mb_width),
            "qp_frame": s.qp_frame,
            "qp_map": qp_map.reshape(s.mb_height, s.mb_width),
        }

    def set_decision_callback(self, callback):
        # Strong reference prevents collection while native code calls Python.
        kind = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(RLXDStats))
        def call(context, stats):
            try:
                return int(bool(callback(self._read_stats(stats.contents))))
            except BaseException as exc:
                self.callback_error = exc
                return 0
        self._callback = kind(call)
        self._lib.rlxd_set_decision_callback.argtypes = [ctypes.c_void_p, kind, ctypes.c_void_p]
        self._lib.rlxd_set_decision_callback.restype = None
        self._lib.rlxd_set_decision_callback(self._enc, self._callback, None)

    # ------------------------------------------------------------- API
    def set_hook(self, active):
        """Toggle the per-MB QP hook at runtime."""
        self._lib.rlxd_set_hook_active(self._enc, 1 if active else 0)
        self.hook = bool(active)

    def set_delta_qp(self, delta_qp_map):
        """delta_qp_map: (mb_height, mb_width) float32 array of QP offsets."""
        m = np.ascontiguousarray(delta_qp_map, dtype=np.float32)
        if m.shape != (self.mb_height, self.mb_width):
            raise ValueError(f"delta_qp shape {m.shape} != "
                             f"({self.mb_height}, {self.mb_width})")
        self._lib.rlxd_set_delta_qp(
            self._enc, m.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

    def encode(self, yuv420):
        """Encode one I420 frame.

        Returns (out_bytes, stats_dict, recon_yuv) â€” all None except out_bytes
        until the lookahead pipeline starts emitting frames. recon_yuv is the
        reconstructed I420 frame as numpy array (H*W*3//2,), aligned with the
        encoded output frame.
        """
        yuv420 = np.ascontiguousarray(yuv420, dtype=np.uint8)
        assert yuv420.size == self._frame_size
        ret = self._lib.rlxd_encode(
            self._enc, yuv420.tobytes(), self._out_buf,
            len(self._out_buf), ctypes.byref(self._stats))
        if ret < 0:
            raise RuntimeError("rlxd_encode failed")
        out = self._out_buf.raw[:self._stats.frame_size // 8] if ret > 0 else None
        stats = self._read_stats() if ret > 0 else None
        recon = None
        if ret > 0 and self._lib.rlxd_get_recon(self._enc, self._recon_buf):
            recon = np.frombuffer(self._recon_buf, dtype=np.uint8).copy()
        return out, stats, recon

    def iter_flush(self):
        """Yield delayed pictures individually, preserving causal decisions."""
        while True:
            ret = self._lib.rlxd_flush(
                self._enc, self._out_buf, len(self._out_buf),
                ctypes.byref(self._stats))
            if ret < 0:
                raise RuntimeError("rlxd_flush failed or callback cancelled")
            if ret == 0:
                break
            recon = None
            if self._lib.rlxd_get_recon(self._enc, self._recon_buf):
                recon = np.frombuffer(self._recon_buf, dtype=np.uint8).copy()
            yield self._out_buf.raw[:self._stats.frame_size // 8], self._read_stats(), recon

    def flush(self):
        return list(self.iter_flush())

    def close(self):
        if self._enc:
            self._lib.rlxd_close(self._enc)
            self._enc = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

