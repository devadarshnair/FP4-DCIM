"""MXINT8 format: 8-bit sign-magnitude integer (1.6 fixed-point, |v| <= 127/64), block 32, UE8M0 scale.

Matches the block-scaled MXINT8 datapath:
  - Block size K = 32 along the last axis
  - Scale exponent X = floor(log2(amax)) + adj(rule), clamped to [-127, 127]
      ocp_floor : adj = 0
      ocp_v11   : adj = [1.m(amax) >= 127.5 / 64]  (OCP MX v1.1 expAdj for 1.6 fixed-point)
      rceil     : adj = [1.m(amax) > 127 / 64]     (never saturates)
  - Elements: q_int = RNE(clamp(|v| / 2^X * 64, 0, 127)) with sign (canonical +0 for q_int == 0)
  - Dequantized value: (signed_q / 64) * 2^X
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .codecs import UE8M0_EMAX, UE8M0_EMIN
from .mx_quant import floor_log2

BLOCK = 32
MAG_MAX = 127
FRAC_SCALE = 64.0
SCALE_RULES = ("ocp_floor", "ocp_v11", "rceil")


@dataclass(frozen=True)
class Int8Block:
    """MXINT8 tensor: signed int8 elements (..., K) in [-127, 127] and UE8M0 scale exponents (..., K/32)."""

    q: np.ndarray
    scale_exp: np.ndarray
    scale_rule: str = "ocp_v11"
    scale_nan: np.ndarray = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.q.dtype != np.int8 or (self.q.size and (self.q.max() > MAG_MAX or self.q.min() < -MAG_MAX)):
            raise ValueError("q must be int8 in [-127, 127]")
        if self.q.shape[-1] % BLOCK:
            raise ValueError(f"last axis {self.q.shape[-1]} not a multiple of {BLOCK}")
        nb_shape = (*self.q.shape[:-1], self.q.shape[-1] // BLOCK)
        if self.scale_nan is None:
            object.__setattr__(self, "scale_nan", np.zeros(nb_shape, dtype=bool))
        if self.scale_exp.shape != nb_shape:
            raise ValueError(f"scale_exp shape {self.scale_exp.shape} != {nb_shape}")

    def blocked_q(self) -> np.ndarray:
        return self.q.reshape(*self.q.shape[:-1], self.q.shape[-1] // BLOCK, BLOCK)

    def dequantize(self) -> np.ndarray:
        s = np.ldexp(1.0, self.scale_exp.astype(np.int32))
        s = np.where(self.scale_nan, np.nan, s)
        qb = self.blocked_q().astype(np.float64) / FRAC_SCALE
        return (qb * s[..., None]).reshape(self.q.shape)


def mxint8_scale_exponent(amax: np.ndarray, rule: str = "ocp_v11") -> np.ndarray:
    """Block amax (float64, >= 0, finite) -> unbiased UE8M0 scale exponent X (int64)."""
    if rule not in SCALE_RULES:
        raise ValueError(f"unknown scale rule {rule!r}; choose from {SCALE_RULES}")
    amax = np.asarray(amax, dtype=np.float64)
    pos = amax > 0
    e = floor_log2(np.where(pos, amax, 1.0))
    frac = np.where(pos, amax, 1.0) / np.ldexp(1.0, e.astype(np.int32))
    if rule == "ocp_floor":
        adj = 0
    elif rule == "ocp_v11":
        adj = (frac >= (127.5 / FRAC_SCALE)).astype(np.int64)
    else:  # rceil
        adj = (frac > (127.0 / FRAC_SCALE)).astype(np.int64)
    x = e + adj
    x = np.where(pos, x, UE8M0_EMIN)
    return np.clip(x, UE8M0_EMIN, UE8M0_EMAX).astype(np.int64)


def quantize_mxint8(x, rule: str = "ocp_v11") -> Int8Block:
    """Quantize a real tensor (last axis multiple of 32) to MXINT8."""
    v = np.asarray(x, dtype=np.float64)
    k = v.shape[-1]
    if k % BLOCK:
        raise ValueError(f"last axis {k} not a multiple of {BLOCK}")
    vb = v.reshape(*v.shape[:-1], k // BLOCK, BLOCK)
    nonfinite = ~np.isfinite(vb).all(axis=-1)
    vb = np.where(np.isfinite(vb), vb, 0.0)
    amax = np.abs(vb).max(axis=-1)
    xexp = mxint8_scale_exponent(amax, rule)
    s = np.ldexp(1.0, xexp[..., None].astype(np.int32))
    mag = np.minimum(np.rint(np.abs(vb) / s * FRAC_SCALE), MAG_MAX).astype(np.int64)
    q = np.where(np.signbit(vb) & (mag > 0), -mag, mag).astype(np.int8)
    q = np.where(nonfinite[..., None], np.int8(0), q)
    return Int8Block(
        q=q.reshape(v.shape), scale_exp=xexp.astype(np.int16), scale_rule=rule, scale_nan=nonfinite
    )


def fq_mxint8_np(x, rule: str = "ocp_v11") -> np.ndarray:
    """Fake-quantize via Int8Block -> float64."""
    return quantize_mxint8(x, rule).dequantize()
