from __future__ import annotations
import numpy as np
from typing import Any, Dict, Sequence

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

def to_np(x: Any, dtype=np.float32) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x.astype(dtype, copy=False)
    return np.array(x, dtype=dtype)

def vec_norm(v: Sequence[float]) -> float:
    v = np.asarray(v, dtype=np.float32)
    return float(np.linalg.norm(v))


def encode_png(rgb: np.ndarray) -> bytes:
    """Encode an (H, W, 3) uint8 array as a PNG using only the standard library."""
    import struct
    import zlib

    img = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, c = img.shape
    if c != 3:
        raise ValueError("encode_png expects an (H, W, 3) array")
    # Each scanline is prefixed with filter type 0 (none).
    raw = np.concatenate([np.zeros((h, 1), dtype=np.uint8), img.reshape(h, w * 3)], axis=1).tobytes()

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
