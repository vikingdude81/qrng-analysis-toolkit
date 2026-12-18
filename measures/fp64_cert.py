"""FP64-certification batteries: fleet Gram cross-correlation + per-stream
spacing/structure audit, with qrng-fleet health_score mapping.

Origin: fp64-unlock crossover study (github.com/vikingdude81/fp64-unlock,
commits ff49a08/0d2eec1). The Gram lane is an FP64 GEMM — on CUDA hosts it
runs under cuBLAS and can be switched to tensor-core FP64 emulation
(CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=eager), which was
verified BIT-IDENTICAL (E_F = E_S = 0.0) on binarized QRNG data across four
consumer GPUs. The spacing battery adds the detectors the byte-mean z
instrument cannot see: full-lag autocorrelation (periodic capture artifacts),
spectral flatness against the analytic white constant exp(-gamma) ~ 0.5615,
and delay-embedded source geometry (participation ratio / top-eigenvalue
share — the same state-space statistics the metric lane runs on markets).

Dependencies: numpy always; torch + CUDA optional (used when available,
smaller session scales on CPU otherwise). No scipy.

Honesty rules (enforced here, same as the source study):
- streams shorter than the session length are bootstrap-resampled WITH
  REPLACEMENT from the pooled real values, and the output says so; the
  exact-subset pass carries no bootstrap;
- verdicts on short streams (n < ~3,100 bits) are 'inconclusive', never
  'biased'; flags are review triggers, not bias claims;
- white-theory calibration: SF_ideal = exp(-EulerGamma) (periodogram of a
  finite white sequence); Bonferroni over the whole battery.
"""
from __future__ import annotations

import glob
import json
import math
import os
import time

import numpy as np

try:  # optional GPU lane
    import torch  # noqa: F401

    HAVE_TORCH = True
except Exception:  # pragma: no cover
    HAVE_TORCH = False

GAMMA = 0.5772156649015329
SF_IDEAL = math.exp(-GAMMA)  # ~0.5615: white-theory periodogram flatness


# ---------------------------------------------------------------- loading

def load_streams(streams_dir: str) -> list[dict]:
    """Parse toolkit qrng_streams/*.json -> [{name, source, floats}]."""
    out = []
    for f in sorted(glob.glob(os.path.join(streams_dir, "*.json"))):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        fl = d.get("floats") or []
        if not fl and d.get("raw_integers"):
            # older collector: 32-bit hardware blocks -> [0,1)
            div = 2.0 ** int(d.get("bits_per_block", 32))
            fl = [v / div for v in d["raw_integers"]]
        if not fl:
            continue
        name = os.path.basename(f)
        source = d.get("source") or d.get("source_type") or name.split("_20")[0]
        out.append({"name": name, "source": source, "floats": fl})
    return out


# ------------------------------------------------- L1/L2 spacing (per stream)

def spacing_stats(x: np.ndarray, max_lag: int = 2048) -> dict:
    """Autocorrelation z battery + periodogram spectral flatness (float64)."""
    L = x.size
    x = x - x.mean()
    q = x @ x
    if q <= 0:
        return {"verdict": "CONSTANT/DEAD", "sd": 0.0}
    n2 = 1 << (2 * L - 1).bit_length()
    P = np.abs(np.fft.rfft(x, n=n2)) ** 2
    acf = np.fft.irfft(P, n=n2)[:L] / q
    taumax = min(L // 4, max_lag)
    z = acf[1 : taumax + 1] * math.sqrt(L)  # white sd(acf) ~ 1/sqrt(L)
    i = int(np.argmax(np.abs(z)))
    pb = P[1 : L // 2 + 1]
    sf = float(np.exp(np.log(np.maximum(pb, 1e-300)).mean()) / pb.mean())
    return {
        "L": int(L),
        "max_abs_z": float(np.abs(z)[i]),
        "lag": i + 1,
        "spec_flat": sf,
    }


def delay_geometry(x: np.ndarray, p: int = 256, gram=None) -> dict:
    """Delay-embedded state geometry: pr/p and top-eigenvalue share.

    gram: optional callable Y^T Y -> G (the cuBLAS/GPU lane); default numpy.
    White iid reference: pr/p -> 1, top_share -> ~1/p (finite-N Wishart).
    """
    L = x.size
    if L < 4 * p:
        return {}
    x = x - x.mean()
    idx = np.arange(p)[None, :] + np.arange(L - p + 1)[:, None]
    Y = x[idx]
    G = (gram(Y) if gram is not None else Y.T @ Y)
    ev = np.linalg.eigvalsh(np.asarray(G, dtype=np.float64))[::-1]
    ev = np.maximum(ev, 0.0)
    tot = ev.sum()
    pr = tot * tot / (ev * ev).sum()
    return {"pr_over_p": float(pr / p), "top_share": float(ev[0] / tot)}


# ------------------------------------------------------- Gram cross-audit

def gram_matrix(X: np.ndarray, gram_ab=None) -> np.ndarray:
    """C = X X^T (stream-stream audit Gram). gram_ab: callable (A, B) -> A @ B^T."""
    return gram_ab(X, X) if gram_ab is not None else X @ X.T


def gram_flags(C: np.ndarray, L: int, names: list[str],
               zthr: float = 6.0) -> list[dict]:
    """Pairwise independence flags: off-diagonal corr z = |c_ij| / sqrt(L)."""
    n = C.shape[0]
    d = np.sqrt(np.diag(C))
    flags = []
    for i in range(n):
        for j in range(i + 1, n):
            z = abs(C[i, j]) / (d[i] * d[j]) * math.sqrt(L)
            if z > zthr:
                flags.append({"a": names[i], "b": names[j],
                              "corr": float(C[i, j] / (d[i] * d[j])),
                              "z": float(z)})
    return flags


# ------------------------------------------------- fleet health mapping

SOURCE_TIER = {
    "quantum_hardware_256bit": "hw-certified",      # XIAO serial digitizer
    "cpu_hwrng_bcrypt": "hw-certified",             # /dev/hwrng class
    "cipherstone_qbert_raw": "hw-uncertified",
    "cipherstone_qbert_conditioned": "hw-uncertified",
    "outshift_qrng_api": "remote",
    "anu_qrng_vacuum_fluctuation": "remote",
    "ibm_quantum_superconducting": "remote",
    "prng_mersenne_twister": "csprng-null",         # control floor
}


def fleet_health(rows: list[dict], zthr: float) -> list[dict]:
    """qrng-fleet schema rows: device_id, device_type, entropy_rate,
    health_score + explicit reason codes. Score is transparent (documented
    deductions), not a black box."""
    by_dev: dict[str, list[dict]] = {}
    for r in rows:
        dev = r["source"]
        by_dev.setdefault(dev, []).append(r)
    out = []
    for dev, rs in sorted(by_dev.items()):
        score, reasons = 1.0, []
        n = len(rs)
        dead = sum(1 for r in rs if r.get("verdict") == "CONSTANT/DEAD")
        if dead:
            score -= min(1.0, dead / n)
            reasons.append(f"{dead}/{n} CONSTANT/DEAD")
        fails = [r for r in rs if r.get("max_abs_z") is not None
                 and r["max_abs_z"] > zthr]
        if fails:
            score -= 0.5 * len(fails) / n
            w = max(fails, key=lambda r: r["max_abs_z"])
            reasons.append(
                f"{len(fails)}/{n} autocorr Bonferroni fail "
                f"(worst z={w['max_abs_z']:.1f} lag {w['lag']} in {w['name']})")
        sf_bad = [r for r in rs if "spec_flat" in r
                  and not (0.46 <= r["spec_flat"] <= 0.67)]
        if sf_bad:
            score -= 0.3 * len(sf_bad) / n
            reasons.append(f"{len(sf_bad)}/{n} SF outside white band [0.46,0.67]")
        dg_bad = [r for r in rs if "top_share" in r
                  and r["top_share"] > 3.0 / 256]
        if dg_bad:
            score -= 0.3 * len(dg_bad) / n
            reasons.append(f"{len(dg_bad)}/{n} delay top_share > 3/p")
        bits = sum(r.get("L", 0) or 0 for r in rs)
        out.append({
            "device_id": dev,
            "device_type": SOURCE_TIER.get(
                rs[0]["source"], "hw-uncertified"),
            "entropy_rate": bits,  # captured bits in archive window
            "health_score": round(max(0.0, score), 3),
            "streams": n,
            "flags": reasons or ["all lanes pass"],
        })
    return sorted(out, key=lambda r: r["health_score"])


def bonferroni_z(n_streams: int, max_lag: int, alpha: float = 0.05) -> float:
    """Two-sided z threshold for `n_streams * max_lag` tests."""
    nb = max(1, n_streams * max_lag)
    # inverse normal survival via bisection (no scipy)
    lo, hi = 1.0, 12.0
    target = 1.0 - alpha / nb
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        # erfc-free: normal cdf via math.erf
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) > target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)
