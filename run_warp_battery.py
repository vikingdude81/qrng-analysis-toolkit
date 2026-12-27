"""run_warp_battery.py — fidelity gate + test-of-tests for the Warp battery.

Frozen gates (fail-closed, one-shot artifact; template: FourD wu-dist):
  G1  integer stats BIT-IDENTICAL vs numpy battery on every real stream:
      ones, longest_run, serial-eq pairs (via chi/corr inputs), 5-bit
      window histogram (32 bins).
  G2  float stats |diff| <= 1e-9: chi2, serial_corr, min_entropy_per_bit.
  G3  adversarial fixtures discriminate: biased p=0.55 stream and a
      constant stream give matching warp/numpy (integer) stats and the
      min-entropy/monobit statistics catch them (regression of the
      2026-11-22 adversary selftest).
Outputs: test-of-tests exact finite-N p-values for every statistic
(M Bernoulli trials per length), plus numpy-vs-warp speed ledger.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from measures.mobius_anchor import battery as np_battery, bits_from_floats
import warp as wp
from measures import warp_battery as wb

TAG = "wb-gate-2026-12-26"
OUT_DIR = os.path.join("analysis", "warp_battery", "2026-12-26")
MC_M = 200_000
FLOAT_TOL = 1e-9


def load_streams():
    rows = []
    for f in sorted(glob.glob("qrng_streams/*.json")):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        fl = d.get("floats")
        if not fl or "count" not in d:
            continue
        rows.append((os.path.basename(f), str(d.get("source", "?")),
                     bits_from_floats(np.asarray(fl, dtype=np.float64))))
    return rows


def _corr_ok(a, b):
    if a is None or b is None:
        return (a is None and (b is None or (isinstance(a, float) and math.isnan(a)))) or \
               (b is None and isinstance(a, float) and math.isnan(a))
    return abs(a - b) <= FLOAT_TOL


def bh_stepup(pvals, alpha=0.01):
    p = np.asarray(pvals, dtype=np.float64)
    m = p.size
    order = np.argsort(p)
    survivors = []
    lim = 0
    for rank, idx in enumerate(order, 1):
        if p[idx] <= alpha * rank / m:
            lim = max(lim, rank)
    for rank, idx in enumerate(order, 1):
        if rank <= lim:
            survivors.append(int(idx))
    return sorted(survivors)


def main():
    t0 = time.time()
    streams = load_streams()
    assert streams, "no raw streams found"
    print(f"streams: {len(streams)}")

    # ---------- numpy reference battery ----------
    t_np0 = time.time()
    np_stats = [np_battery(b) for _, _, b in streams]
    t_np = time.time() - t_np0

    # ---------- warp battery (batch) ----------
    total = sum(b.size for _, _, b in streams)
    flat = np.concatenate([b for _, _, b in streams]).astype(np.int8)
    offs, lens, cur = [], [], 0
    for _, _, b in streams:
        offs.append(cur)
        lens.append(int(b.size))
        cur += b.size
    t_wp0 = time.time()
    wp_stats = wb.battery_warp(flat, offs, lens)
    t_wp = time.time() - t_wp0

    # ---------- gates G1/G2 ----------
    fails = []
    for i, (name, src, b) in enumerate(streams):
        ns, ws, nb = np_stats[i], wp_stats[i], lens[i]
        if int(ns["n_bits"]) != int(ws["n_bits"]):
            fails.append((name, "n_bits"))
            continue
        ones_np = int(b.sum())
        if ones_np != ws["ones"]:
            fails.append((name, "ones"))
        if ns["longest_run"] != ws["longest_run"]:
            fails.append((name, "longest_run"))
        hist_np = np.bincount(
            _windows5(b), minlength=32).astype(np.int64)
        if not np.array_equal(hist_np, ws["hist5"]):
            fails.append((name, "hist5"))
        if abs(ns["monobit_z"] - ws["monobit_z"]) > FLOAT_TOL:
            fails.append((name, "monobit_z"))
        if "block_chi2_128" in ns:
            if abs(ns["block_chi2_128"]["chi2"] - ws["chi2"]) > FLOAT_TOL:
                fails.append((name, "chi2"))
        if not _corr_ok(ns["serial_corr"], ws["serial_corr"]):
            fails.append((name, "serial_corr"))
        if abs(ns["min_entropy_per_bit"] - ws["min_entropy"]) > FLOAT_TOL:
            fails.append((name, "min_entropy"))

    # ---------- G3 adversarial fixtures ----------
    rng = np.random.default_rng(20261122)
    fixtures = {
        "fair": (rng.random(4000) >= 0.5).astype(np.int8),
        "biased_p55": (rng.random(4000) >= 0.45).astype(np.int8),
        "const": np.ones(4000, dtype=np.int8),
        "dup_block": np.tile((rng.random(10) >= 0.5).astype(np.int8), 400),
    }
    fx_names = list(fixtures)
    fx_flat = np.concatenate([fixtures[k] for k in fx_names])
    fx_off, fx_len, c = [], [], 0
    for k in fx_names:
        fx_off.append(c)
        fx_len.append(fixtures[k].size)
        c += fixtures[k].size
    fx_w = wb.battery_warp(fx_flat, fx_off, fx_len)
    fx_np = [np_battery(fixtures[k]) for k in fx_names]
    g3 = {"match_int": True, "match_float": True, "discriminates": True}
    for i, k in enumerate(fx_names):
        if fx_np[i]["longest_run"] != fx_w[i]["longest_run"]:
            g3["match_int"] = False
        if (not _corr_ok(fx_np[i]["serial_corr"], fx_w[i]["serial_corr"])
                or abs(fx_np[i]["min_entropy_per_bit"]
                       - fx_w[i]["min_entropy"]) > FLOAT_TOL):
            g3["match_float"] = False
    if abs(fx_w[1]["monobit_z"]) < 5 or fx_w[2]["min_entropy"] > 0.5 \
            or fx_w[3]["min_entropy"] > 0.5:
        g3["discriminates"] = False
    if fx_w[0]["monobit_z"] > 5:
        g3["discriminates"] = False

    g12_pass = not fails
    print(f"G1/G2 per-stream: {'PASS' if g12_pass else 'FAIL ' + str(fails[:6])}")
    print(f"G3 fixtures: {g3}")

    # ---------- test-of-tests nulls (exact finite-N) ----------
    lengths = sorted(set(lens))
    lengths = [L for L in lengths if L <= 12000]
    nulls = {}
    t_mc0 = time.time()
    for L in lengths:
        nulls[L] = wb.mc_null(L, MC_M)
    t_mc = time.time() - t_mc0

    # numpy MC timing sample for the speed ledger
    t_npmc0 = time.time()
    _ = [np_battery((np.random.default_rng(1000 + r).random(lengths[0])
                     >= 0.5).astype(np.int8)) for r in range(5000)]
    t_npmc = time.time() - t_npmc0

    # ---------- exact p-values for the real archive ----------
    pool = []
    per_stream = {}
    for i, (name, src, b) in enumerate(streams):
        L = lens[i]
        nl = nulls.get(L)
        if nl is None:
            continue
        ws = wp_stats[i]
        obs = {"monobit_absz": abs(ws["monobit_z"]),
               "longest_run": ws["longest_run"],
               "serial_absr": abs(ws["serial_corr"] or 0.0),
               "min_entropy": ws["min_entropy"]}
        null_obs = {"monobit_absz": np.abs(nl["monobit_z"]) if "monobit_z" in nl else (nl["ones"] - L / 2) / math.sqrt(L / 4),
                    "longest_run": nl["longest_run"].astype(np.float64),
                    "serial_absr": np.abs(nl["serial_corr"]),
                    "min_entropy": nl["min_entropy"]}
        ent = {}
        for k, ov in obs.items():
            pv = wb.exact_p(null_obs[k], ov)["p"]
            ent[k] = pv
            pool.append(pv)
        per_stream[name] = {"source": src, "n": L, "p": ent}
    m_pool = len(pool)
    alpha = 0.01
    surv_idx = bh_stepup(pool, alpha)
    survivors = []
    for idx in surv_idx:
        sidx = idx // 4
        stat = ["monobit_absz", "longest_run", "serial_absr", "min_entropy"][idx % 4]
        nm = list(per_stream)[sidx]
        survivors.append({"stream": nm, "stat": stat, "p": pool[idx]})

    # ---------- artifact ----------
    ok = g12_pass and all(g3.values())
    report = {
        "tag": TAG,
        "streams": len(streams),
        "total_bits": int(total),
        "G1_G2_BITEXACT_FLOAT1e9": g12_pass,
        "fails": fails[:20],
        "G3": g3,
        "speed_ledger": {
            "numpy_battery_all_streams_s": round(t_np, 3),
            "warp_battery_all_streams_s": round(t_wp, 3),
            "numpy_MC_5000_at": lengths[0], "numpy_MC_5000_s": round(t_npmc, 3),
            "warp_MC_total_M": MC_M * len(lengths),
            "warp_MC_total_s": round(t_mc, 3),
            "MC_speedup_scaled": round(
                (t_npmc / 5000) / ((t_mc / (MC_M * len(lengths)))
                                   if t_mc > 0 else 1e-9), 1),
        },
        "nulls_M_per_length": MC_M,
        "null_lengths": lengths,
        "p_pool_size": m_pool,
        "BH_survivors_alpha01": survivors,
        "verdict": "PASS" if ok else "FAIL",
        "runtime_s": round(time.time() - t0, 1),
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "warp_battery_report.json")
    if os.path.exists(out):
        print("ARTIFACT EXISTS — refusing overwrite (fail-closed one-shot)")
        sys.exit(2)
    if not ok:
        print("FIDELITY GATE FAIL — no artifact written")
        print(json.dumps(report["fails"][:10], indent=1))
        sys.exit(1)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print("ARTIFACT:", out)
    print(json.dumps(report["speed_ledger"], indent=1))
    print("BH survivors:", len(survivors), survivors[:8])


def _windows5(b: np.ndarray) -> np.ndarray:
    n = b.size
    nw = n // 5
    idx = np.zeros(nw, dtype=np.int16)
    for k in range(5):
        idx |= b[k:nw * 5:5][:nw].astype(np.int16) << k
    return idx


if __name__ == "__main__":
    main()
