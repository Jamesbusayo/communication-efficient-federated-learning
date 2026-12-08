"""Binary model-update codec. All accounting uses len(encoded_packet)."""
import struct
import numpy as np

HEADER = struct.Struct("<4sBI")  # magic, encoding id, vector size
MAGIC = b"FLC1"
DENSE, HALF, INT8, SPARSE = range(4)


def encode(vector, method="none", keep_fraction=0.1, max_bytes=None):
    x = np.ascontiguousarray(vector, dtype="<f4").reshape(-1)
    n = x.size
    if not n or n >= 2**32 or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite float32 vector")
    if method == "none":
        code, body = DENSE, x.tobytes()
    elif method == "fp16":
        if np.max(np.abs(x)) > np.finfo(np.float16).max:
            raise ValueError("FP16 overflow")
        code, body = HALF, x.astype("<f2").tobytes()
    elif method == "int8":
        scale = np.float32(max(float(np.max(np.abs(x))) / 127, float(np.finfo(np.float32).tiny)))
        q = np.clip(np.rint(x / scale), -127, 127).astype(np.int8)
        code, body = INT8, struct.pack("<f", scale) + q.tobytes()
    elif method in ("topk", "adaptive"):
        if method == "adaptive":
            if max_bytes is None or max_bytes < HEADER.size + 4:
                raise ValueError("Budget too small even for empty sparse packet")
            if max_bytes >= HEADER.size + 4*n:
                return encode(x, "none")
            k = min(n, (max_bytes - HEADER.size - 4)//8)
        else:
            if not 0 < keep_fraction <= 1:
                raise ValueError("Invalid keep fraction")
            k = max(1, int(np.ceil(n*keep_fraction)))
        idx = np.argpartition(np.abs(x), n-k)[n-k:] if k else np.empty(0, dtype=int)
        idx = np.sort(idx).astype("<u4")
        code, body = SPARSE, struct.pack("<I", k) + idx.tobytes() + x[idx].tobytes()
    else:
        raise ValueError(f"Unknown method: {method}")
    return HEADER.pack(MAGIC, code, n) + body


def decode(packet, expected_n=None):
    if len(packet) < HEADER.size:
        raise ValueError("Truncated header")
    magic, code, n = HEADER.unpack_from(packet)
    if magic != MAGIC or n == 0 or (expected_n is not None and n != expected_n):
        raise ValueError("Invalid packet header or model size")
    body = memoryview(packet)[HEADER.size:]
    if code in (DENSE, HALF):
        dtype = "<f4" if code == DENSE else "<f2"
        if len(body) != n*np.dtype(dtype).itemsize:
            raise ValueError("Invalid dense length")
        out = np.frombuffer(body, dtype=dtype).astype(np.float32)
    elif code == INT8:
        if len(body) != n+4:
            raise ValueError("Invalid int8 length")
        scale, = struct.unpack_from("<f", body)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid quantisation scale")
        out = np.frombuffer(body[4:], dtype=np.int8).astype(np.float32)*scale
    elif code == SPARSE:
        if len(body) < 4:
            raise ValueError("Truncated sparse count")
        k, = struct.unpack_from("<I", body)
        if k > n or len(body) != 4+8*k:
            raise ValueError("Invalid sparse length")
        idx = np.frombuffer(body[4:4+4*k], dtype="<u4")
        if np.any(idx >= n) or np.unique(idx).size != k:
            raise ValueError("Invalid sparse indices")
        out = np.zeros(n, dtype=np.float32)
        out[idx] = np.frombuffer(body[4+4*k:], dtype="<f4")
    else:
        raise ValueError("Unknown encoding")
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite decoded vector")
    return out


def compress_update(delta, residual, method, keep_fraction=0.1, max_bytes=None, error_feedback=False):
    corrected = delta + residual if error_feedback else delta
    packet = encode(corrected, method, keep_fraction, max_bytes)
    reconstructed = decode(packet, delta.size)
    next_residual = corrected - reconstructed if error_feedback else np.zeros_like(delta)
    return packet, next_residual
