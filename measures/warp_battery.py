"""warp_battery.py — NVIDIA Warp port of the mobius_anchor statistical battery.

Mirrors measures/mobius_anchor.py::battery EXACTLY (same definitions, same
block/window structure) on GPU, one thread per stream (real streams) or one
thread per Monte-Carlo trial (test-of-tests null calibration).

Fidelity contract (enforced by run_warp_battery.py):
  * integer stats (ones, block sums, longest run, 5-bit-window histograms,
    serial-equal counts) are BIT-IDENTICAL vs the numpy battery;
  * float stats (chi2, serial_corr, min-entropy) within 1e-9;
  * MC bits come from a host-fixed splitmix64 hash stream: pure integer
    arithmetic, so nulls are bit-identical across GPUs (same recipe that
    made the FourD wu-dist gate replay exactly on 5090 vs 4070Ti).

Why GPU: the test-of-tests layer. Finite-N null distributions for every
statistic (M up to millions of ideal Bernoulli trials) turn "inconclusive
at n<=3100 bits" into exact calibrated p-values, and whole-archive battery
re-runs become one launch.
"""
from __future__ import annotations

import math
import numpy as np
import warp as wp

wp.init()

BS = 128          # block-frequency block size (mirrors numpy battery)
W5 = 5            # min-entropy window width
GOLD64 = wp.uint64(0x9E3779B97F4A7C15)
SALT64 = wp.uint64(0xBF58476D1CE4E5B9)


@wp.func
def mix64(x: wp.uint64) -> wp.uint64:
    x = x ^ (x >> wp.uint64(30))
    x = x * wp.uint64(0xBF58476D1CE4E5B9)
    x = x ^ (x >> wp.uint64(27))
    x = x * wp.uint64(0x94D049BB133111EB)
    return x ^ (x >> wp.uint64(31))


@wp.func
def hash_bit(trial: int, j: int, salt: int) -> int:
    h = mix64(wp.uint64(trial + 1) * GOLD64
              + (wp.uint64(j >> 5) + wp.uint64(salt + 1)) * SALT64)
    return int((h >> wp.uint64(j & 31)) & wp.uint64(1))


@wp.kernel
def battery_one(bits: wp.array(dtype=wp.int8),
                offset: int, n: int,
                out_ones: wp.array(dtype=wp.int32),
                out_lr: wp.array(dtype=wp.int32),
                out_eq: wp.array(dtype=wp.int32),
                out_first: wp.array(dtype=wp.int32),
                out_last: wp.array(dtype=wp.int32),
                out_chi: wp.array(dtype=wp.float64),
                out_hist: wp.array(dtype=wp.int32),
                row: int):
    """One thread: full battery pass over bits[offset:offset+n] (0/1 int8).
    Mirrors numpy battery structure: blocks of 128 over the first
    (n//128)*128 bits; 5-bit windows over the first (n//5)*5 bits;
    longest run + serial-equal pairs over the whole stream."""
    ones = wp.int32(0)
    eq = wp.int32(0)
    cur = wp.int32(0)
    lr = wp.int32(0)
    prev = wp.int32(-1)
    blk_sum = wp.float64(0.0)
    chi = wp.float64(0.0)
    v5 = wp.int32(0)
    nw5 = (n // W5) * W5
    first = wp.int32(0)
    last = wp.int32(0)
    for j in range(n):
        bit = int(bits[offset + j])
        ones += bit
        if j == 0:
            first = bit
            cur = 1
        else:
            if bit == prev:
                cur += 1
                eq += 1
                if cur > lr:
                    lr = cur
            else:
                cur = 1
        prev = bit
        last = bit
        blk_sum += wp.float64(bit)
        if (j + 1) % BS == 0:
            d = blk_sum - wp.float64(BS / 2)
            chi += (d * d) / wp.float64(BS / 4)
            blk_sum = wp.float64(0.0)
        v5 |= bit << (j % W5)
        if (j + 1) % W5 == 0 and (j + 1) <= nw5:
            wp.atomic_add(out_hist, row * 32 + v5, 1)
            v5 = 0
    out_ones[row] = ones
    out_lr[row] = lr if n > 1 else n
    out_eq[row] = eq
    out_first[row] = first
    out_last[row] = last
    out_chi[row] = chi


@wp.kernel
def battery_mc(n: int, salt: int,
               out_ones: wp.array(dtype=wp.int32),
               out_lr: wp.array(dtype=wp.int32),
               out_eq: wp.array(dtype=wp.int32),
               out_first: wp.array(dtype=wp.int32),
               out_last: wp.array(dtype=wp.int32),
               out_chi: wp.array(dtype=wp.float64),
               out_hist: wp.array(dtype=wp.int32)):
    """One thread per Bernoulli trial; bits from splitmix64 hash stream."""
    row = wp.tid()
    ones = wp.int32(0)
    eq = wp.int32(0)
    cur = wp.int32(0)
    lr = wp.int32(0)
    prev = wp.int32(-1)
    blk_sum = wp.float64(0.0)
    chi = wp.float64(0.0)
    v5 = wp.int32(0)
    nw5 = (n // W5) * W5
    first = wp.int32(0)
    last = wp.int32(0)
    for j in range(n):
        bit = hash_bit(row, j, salt)
        ones += bit
        if j == 0:
            first = bit
            cur = 1
        else:
            if bit == prev:
                cur += 1
                eq += 1
                if cur > lr:
                    lr = cur
            else:
                cur = 1
        prev = bit
        last = bit
        blk_sum += wp.float64(bit)
        if (j + 1) % BS == 0:
            d = blk_sum - wp.float64(BS / 2)
            chi += (d * d) / wp.float64(BS / 4)
            blk_sum = wp.float64(0.0)
        v5 |= bit << (j % W5)
        if (j + 1) % W5 == 0 and (j + 1) <= nw5:
            wp.atomic_add(out_hist, row * 32 + v5, 1)
            v5 = 0
    out_ones[row] = ones
    out_lr[row] = lr if n > 1 else n
    out_eq[row] = eq
    out_first[row] = first
    out_last[row] = last
    out_chi[row] = chi


def stats_from(out_ones, out_lr, out_eq, out_first, out_last, out_chi,
               out_hist, n: int, rows: int) -> dict:
    """Assemble the numpy-battery statistics from kernel outputs.
    serial_corr uses the exact integer identity for +-1 sequences
    (agreement with np.corrcoef ~1e-15; gated at 1e-9)."""
    ones = out_ones.numpy()
    lr = out_lr.numpy()
    eq = out_eq.numpy()
    first = out_first.numpy()
    last = out_last.numpy()
    chi = out_chi.numpy()
    hist = out_hist.numpy().reshape(rows, 32)
    N = float(n)
    Nm = float(n - 1)  # serial pairs count (numpy corrcoef over n-1 pairs)
    A = (ones - last) * 2 - (n - 1)
    B = (ones - first) * 2 - (n - 1)
    P = eq * 2 - (n - 1)
    num = Nm * P - A * B
    den = np.sqrt((Nm * Nm - A * A) * (Nm * Nm - B * B))
    with np.errstate(invalid="ignore"):
        r = num / den
    nb = n // BS
    nw = n // W5
    z = (ones - n / 2) / math.sqrt(n / 4)
    pmax = hist.max(axis=1) / nw
    ment = -np.log2(np.maximum(pmax, 1e-12)) / W5
    return {"n_bits": n, "ones": ones, "monobit_z": z,
            "chi2": chi, "nb_blocks": nb, "chi2_ratio": chi / (nb - 1),
            "longest_run": lr,
            "serial_corr": r,
            "hist5": hist, "min_entropy": ment}


def battery_warp(bits_flat: np.ndarray, offsets: list[int],
                 lengths: list[int]) -> list[dict]:
    """Batch battery over packed int8 bit streams. Returns one stats dict
    per stream with scalar values."""
    bits = wp.array(bits_flat, dtype=wp.int8)
    rows = len(offsets)
    per_len: dict[int, list[int]] = {}
    for i, L in enumerate(lengths):
        per_len.setdefault(L, []).append(i)
    results = [None] * rows
    for L, idxs in per_len.items():
        for i in idxs:
            o_ = wp.zeros(1, dtype=wp.int32)
            o_l = wp.zeros(1, dtype=wp.int32)
            o_e = wp.zeros(1, dtype=wp.int32)
            o_f = wp.zeros(1, dtype=wp.int32)
            o_t = wp.zeros(1, dtype=wp.int32)
            c_ = wp.zeros(1, dtype=wp.float64)
            h_ = wp.zeros(32, dtype=wp.int32)
            wp.launch(kernel=battery_one, dim=1,
                      inputs=[bits, offsets[i], L, o_, o_l, o_e, o_f, o_t,
                              c_, h_, 0])
            st = stats_from(o_, o_l, o_e, o_f, o_t, c_, h_, L, 1)
            results[i] = {k: (v[0] if isinstance(v, np.ndarray) and v.shape
                              == (1,) else v) for k, v in st.items()}
            results[i]["hist5"] = np.asarray(st["hist5"][0], dtype=np.int64)
            results[i]["ones"] = int(st["ones"][0])
            results[i]["longest_run"] = int(st["longest_run"][0])
            results[i]["monobit_z"] = float(st["monobit_z"][0])
            results[i]["chi2"] = float(st["chi2"][0])
            results[i]["serial_corr"] = (float(st["serial_corr"][0])
                                         if np.isfinite(st["serial_corr"][0])
                                         else None)
            results[i]["min_entropy"] = float(st["min_entropy"][0])
    return results


def mc_null(n: int, M: int, salt: int = 0, chunk: int = 250_000) -> dict:
    """Test-of-tests: M ideal Bernoulli trials of length n, batched."""
    acc = {k: [] for k in ("ones", "longest_run", "chi2", "serial_corr",
                           "min_entropy", "chi2_ratio")}
    done = 0
    while done < M:
        m = min(chunk, M - done)
        o_ = wp.zeros(m, dtype=wp.int32)
        o_l = wp.zeros(m, dtype=wp.int32)
        o_e = wp.zeros(m, dtype=wp.int32)
        o_f = wp.zeros(m, dtype=wp.int32)
        o_t = wp.zeros(m, dtype=wp.int32)
        c_ = wp.zeros(m, dtype=wp.float64)
        h_ = wp.zeros(m * 32, dtype=wp.int32)
        wp.launch(kernel=battery_mc, dim=m,
                  inputs=[n, salt + done, o_, o_l, o_e, o_f, o_t, c_, h_])
        st = stats_from(o_, o_l, o_e, o_f, o_t, c_, h_, n, m)
        for k in acc:
            v = st[k]
            acc[k].append(v.astype(np.float64) if not isinstance(v, np.ndarray)
                          else np.asarray(v))
        done += m
    out = {k: np.concatenate(v) for k, v in acc.items()}
    out["n"] = n
    out["M"] = M
    return out


def exact_p(null_vals: np.ndarray, obs: float, greater: bool = True) -> dict:
    """Exact MC p-value: (1 + #{null >= obs}) / (1 + M)."""
    cmp = (null_vals >= obs) if greater else (null_vals <= obs)
    k = int(np.count_nonzero(cmp))
    M = null_vals.size
    return {"obs": float(obs), "null_ge_count": k, "M": M,
            "p": (1 + k) / (1 + M),
            "p_lo": (1 + k - math.sqrt(max(k, 1))) / (1 + M),
            "p_hi": (1 + k + math.sqrt(max(k, 1))) / (1 + M)}
