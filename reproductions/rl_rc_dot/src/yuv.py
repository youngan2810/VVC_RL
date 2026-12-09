"""YUV (I420) <-> RGB helpers (numpy-only, BT.601 limited range)."""
import numpy as np


def i420_to_rgb(yuv, w, h):
    """yuv: (H*W*3//2,) uint8 I420. Returns (H,W,3) uint8 RGB."""
    yuv = np.ascontiguousarray(yuv, dtype=np.uint8)
    y = yuv[:w * h].reshape(h, w).astype(np.float32)
    u = yuv[w * h:w * h + w * h // 4].reshape(h // 2, w // 2).astype(np.float32)
    v = yuv[w * h + w * h // 4:].reshape(h // 2, w // 2).astype(np.float32)
    u = u.repeat(2, 0).repeat(2, 1) - 128.0
    v = v.repeat(2, 0).repeat(2, 1) - 128.0
    # video.py explicitly converts decoder output to BT.601 limited-range I420.
    y = (y - 16.0) * (255.0 / 219.0)
    u *= 255.0 / 224.0
    v *= 255.0 / 224.0
    r = y + 1.402 * v
    g = y - 0.344136 * u - 0.714136 * v
    b = y + 1.772 * u
    rgb = np.stack([r, g, b], -1)
    return np.rint(np.clip(rgb, 0, 255)).astype(np.uint8)


def rgb_to_i420(rgb):
    """rgb: (H,W,3) uint8. Returns (H*W*3//2,) uint8 I420."""
    rgb = np.ascontiguousarray(rgb, dtype=np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 16.0 + (219.0 / 255.0) * (0.299 * r + 0.587 * g + 0.114 * b)
    u = 128.0 + (224.0 / 255.0) * (-0.168736 * r - 0.331264 * g + 0.5 * b)
    v = 128.0 + (224.0 / 255.0) * (0.5 * r - 0.418688 * g - 0.081312 * b)
    h, w = y.shape
    u = u.reshape(h // 2, 2, w // 2, 2).mean((1, 3))
    v = v.reshape(h // 2, 2, w // 2, 2).mean((1, 3))
    yuv = np.concatenate([
        np.rint(np.clip(y, 16, 235)).astype(np.uint8).ravel(),
        np.rint(np.clip(u, 16, 240)).astype(np.uint8).ravel(),
        np.rint(np.clip(v, 16, 240)).astype(np.uint8).ravel(),
    ])
    return yuv

