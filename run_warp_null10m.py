"""run_warp_null10m.py — deep finite-N null battery: M=10,000,000 trials per
length (p-floor 1e-7). Full-archive exact p-values with BH; reports the
Bonferroni threshold headroom. One-shot fail-closed artifact.

Reuses measures/warp_battery (bit-identical hash-RNG nulls, verified against
the numpy battery by wb-gate-2026-12-26).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warp as wp
from measures import warp_battery as wb
from measures.mobius_anchor import bits_from_floats
from run_warp_battery import load_streams, bh_stepup, _corr_ok  # noqa: E402

TAG = "wb-null-10m-2026-12-26"
M = 10_000_000
OUT = os.path.join("analysis", "warp_battery", "2026-12-26",
                   "null10m_report.json")
LENGTHS = [232, 1000, 2000, 2100, 3100, 4000, 10000]


def mc_null_lite(n: int, M: int, salt: int, chunk: int = 250_000) -> dict:
    acc = {"ones": [], "longest_run": [], "chi2": [], "serial_corr": [],
           "min_entropy": []}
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
        wp.launch(kernel=wb.battery_mc, dim=m,
                  inputs=[n, salt + done, o_, o_l, o_e, o_f, o_t, c_, h_])
        st = wb.stats_from(o_, o_l, o_e, o_f, o_t, c_, h_, n, m)
        acc["ones"].append(st["ones"])
        acc["longest_run"].append(st["longest_run"].astype(np.float64))
        acc["chi2"].append(st["chi2"])
        acc["serial_corr"].append(st["serial_corr"])
        acc["min_entropy"].append(st["min_entropy"])
        done += m
    out = {}
    ones = np.concatenate(acc["ones"])
    out["abs_z"] = np.abs((ones - n / 2) / math.sqrt(n / 4))
    out["longest_run"] = np.concatenate(acc["longest_run"])
    chi = np.concatenate(acc["chi2"])
    nb = n // 128
    out["chi2_ratio"] = chi / (nb - 1) if nb > 1 else None
    sc = np.concatenate(acc["serial_corr"])
    out["serial_absr"] = np.abs(sc)
    out["min_entropy"] = np.concatenate(acc["min_entropy"])
    return out


def main():
    t0 = time.time()
    if os.path.exists(OUT):
        print("ARTIFACT EXISTS — refusing overwrite (fail-closed one-shot)")
        sys.exit(2)
    print(f"M={M} per length; lengths={LENGTHS}")
    nulls = {}
    for i, L in enumerate(LENGTHS):
        t1 = time.time()
        nulls[L] = mc_null_lite(L, M, salt=10_000 * i)
        nz = nulls[L]["abs_z"]
        print(f"  N={L}: {time.time()-t1:.1f}s  "
              f"|z| p99={np.quantile(nz, 0.99):.2f} "
              f"lr_p99={np.quantile(nulls[L]['longest_run'], 0.99):.0f} "
              f"ment_p01={np.quantile(nulls[L]['min_entropy'], 0.01):.4f}")

    streams = load_streams()
    offs, lens, cur = [], [], 0
    bits = []
    for _, _, b in streams:
        offs.append(cur)
        lens.append(int(b.size))
        bits.append(b)
        cur += b.size
    flat = np.concatenate(bits).astype(np.int8)
    wp_stats = wb.battery_warp(flat, offs, lens)

    stats_names = ["monobit_absz", "longest_run", "serial_absr",
                   "min_entropy", "chi2_ratio"]
    pool = []
    rows = []
    for i, (name, src, b) in enumerate(streams):
        L = lens[i]
        nl = nulls.get(L)
        if nl is None:
            continue
        ws = wp_stats[i]
        ent = {"stream": name, "source": src, "n": L, "p": {}}
        obs = {"monobit_absz": abs(ws["monobit_z"]),
               "longest_run": float(ws["longest_run"]),
               "serial_absr": abs(ws["serial_corr"]) if ws["serial_corr"] is not None else None,
               "min_entropy": ws["min_entropy"],
               "chi2_ratio": (ws["chi2"] / (L // 128 - 1)) if L // 128 > 1 else None}
        for s in stats_names:
            if obs[s] is None or nl.get(s) is None:
                continue
            two_sided = s in ("monobit_absz", "serial_absr")
            ov = obs[s]
            if s == "chi2_ratio":
                ov = max(ov, 1.0 / ov) if ov > 0 else float("inf")
                pv = wb.exact_p(np.maximum(nl[s], 1.0 / np.where(nl[s] > 0, nl[s], 1e9)), ov)["p"]
            else:
                pv = wb.exact_p(nl[s], ov)["p"]
            ent["p"][s] = pv
            pool.append(pv)
            rows.append((name, s, pv))
    m_pool = len(pool)
    surv_idx = bh_stepup(pool, 0.01)
    survivors = [{"stream": rows[i][0], "stat": rows[i][1], "p": rows[i][2]}
                 for i in surv_idx]
    bonf_thr = 0.05 / m_pool

    report = {
        "tag": TAG, "M_per_length": M, "lengths": LENGTHS,
        "p_floor": 1.0 / (1 + M),
        "pool_size": m_pool,
        "bonferroni_alpha05_threshold": bonf_thr,
        "BH_alpha01_survivors": survivors,
        "n_survivors": len(survivors),
        "runtime_s": round(time.time() - t0, 1),
        "verdict_note": ("exact finite-N p; survivors expected = dead "
                         "CipherStone channels only if archive unchanged"),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print("ARTIFACT:", OUT)
    print("pool:", m_pool, "bonf thr:", f"{bonf_thr:.2e}",
          "survivors:", len(survivors))
    for s in survivors[:15]:
        print("  ", s["stream"], s["stat"], f"p={s['p']:.2e}")


if __name__ == "__main__":
    main()
