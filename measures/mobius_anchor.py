"""mobius_anchor.py — the Mobius/Mertens randomness anchor for QRNG auditing.

Motivation (2026-11-22): with RH formally certified (Alpoege/Claude Lean proof,
Lean+Mathlib joint statement 2026-11-21), the equivalence
    RH  <=>  M(n) = sum_{k<=n} mu(k) = O(n^{1/2+eps})
is a THEOREM-grade statement that the Mobius function -- a fully DETERMINISTIC
sequence -- is indistinguishable from an ideal fair-coin walk up to sqrt(n)
noise (up to eps in the exponent). That makes mu(n) the ideal calibration
ANCHOR for entropy work: a deterministic reference stream with a provable
randomness budget, sitting between "trivially structured" and "quantum random".

This module computes:
  * mu(n) via linear sieve;
  * the Mertens walk M(n) vs sqrt(n) band, compared with seeded fair-coin walks;
  * a shared statistical battery (block frequency chi2, longest run, serial
    correlation, byte-level min-entropy) applicable to BOTH the anchor
    (mu restricted to squarefree n, +-1) and any QRNG float stream.

Grade discipline: anchor band = THEOREM-ADJACED (RH-certified asymptotics,
finite-n measured here = empirical grade); stream verdicts = empirical grade.
"""
from __future__ import annotations

import math
import numpy as np


def mobius_sieve(n: int) -> np.ndarray:
    """Linear sieve for the Mobius function mu(0..n) as int8."""
    mu = np.zeros(n + 1, dtype=np.int8)
    mu[1] = 1
    primes: list[int] = []
    is_comp = np.zeros(n + 1, dtype=bool)
    for i in range(2, n + 1):
        if not is_comp[i]:
            primes.append(i)
            mu[i] = -1
        for p in primes:
            ip = i * p
            if ip > n:
                break
            is_comp[ip] = True
            if i % p == 0:
                mu[ip] = 0
                break
            mu[ip] = -mu[i]
    return mu


def mertens_walk(mu: np.ndarray, checkpoints) -> dict:
    """M(n)/sqrt(n) at checkpoints, plus a fair-coin comparison band
    (200 seeded +/-1 walks, same checkpoints)."""
    M = np.cumsum(mu.astype(np.float64))
    anch = {}
    for n in checkpoints:
        anch[n] = float(M[n] / math.sqrt(n))
    rng = np.random.default_rng(20261122)
    coin_vals = {c: [] for c in checkpoints}
    nmax = max(checkpoints)
    for _ in range(200):
        W = np.cumsum(rng.choice([-1, 1], size=nmax))
        for c in checkpoints:
            coin_vals[c].append(W[c - 1] / math.sqrt(c))
    band = {}
    for c in checkpoints:
        v = np.array(coin_vals[c])
        band[c] = {"mean_abs": float(np.mean(np.abs(v))),
                   "p95_abs": float(np.percentile(np.abs(v), 95)),
                   "max_abs": float(np.max(np.abs(v)))}
    return {"anchor_M_over_sqrtn": anch, "coin_band": band}


def bits_from_floats(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x) >= 0.5).astype(np.int8)


def battery(bits: np.ndarray) -> dict:
    """Shared statistical battery over a +/-1... here 0/1 bit array."""
    b = np.asarray(bits, dtype=np.int8)
    n = b.size
    out: dict = {"n_bits": int(n)}
    ones = int(b.sum())
    z = (ones - n / 2) / math.sqrt(n / 4)
    out["monobit_z"] = float(z)
    # block frequency chi2, block = 128 bits
    bs = 128
    nb = n // bs
    if nb >= 10:
        blocks = b[: nb * bs].reshape(nb, bs).sum(axis=1)
        chi2 = float(np.sum((blocks - bs / 2) ** 2 / (bs / 4)))
        out["block_chi2_128"] = {"chi2": chi2, "df": nb - 1,
                                 "ratio": chi2 / (nb - 1)}
    # longest run of equal bits
    d = np.diff(b)
    flip = np.flatnonzero(d != 0)
    runs = np.diff(np.concatenate(([-1], flip, [n - 1])))
    out["longest_run"] = int(runs.max()) if runs.size else 0
    out["longest_run_expected"] = round(math.log2(max(n, 2)), 1)
    # serial correlation
    x = b.astype(np.float64) * 2 - 1
    out["serial_corr"] = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    # min-entropy from 5-bit windows (collision max)
    w = 5
    nw = n // w
    idx = np.zeros(nw, dtype=np.int16)
    for k in range(w):
        idx |= b[k:nw * w:w][:nw].astype(np.int16) << k
    cnt = np.bincount(idx, minlength=2**w)
    pmax = cnt.max() / nw
    out["min_entropy_per_bit"] = float(-math.log2(max(pmax, 1e-12)) / w)
    return out


def anchor_sequence(mu: np.ndarray) -> np.ndarray:
    """mu restricted to squarefree n (drop zeros), mapped to bits: +1->1, -1->0."""
    sf = mu[1:][mu[1:] != 0]
    return ((sf + 1) // 2).astype(np.int8)
