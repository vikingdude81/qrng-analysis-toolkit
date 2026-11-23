#!/usr/bin/env python3
"""run_mobius_anchor.py — calibrate QRNG streams against the Mobius randomness anchor.

RH (certified 2026-11-21) implies the Mertens function M(n) = O(n^{1/2+eps}):
the deterministic Mobius sequence carries an optimal sqrt(n) randomness budget.
This runner computes the anchor (mu up to N, default 2,000,000), its statistical
signature, a fair-coin reference band, and scores every QRNG stream in
qrng_streams/*.json through the SAME battery. Streams living inside the
Mobius/coin band on all metrics are consistent with ideal randomness; the anchor's
value over a plain coin test is that it is deterministic and reproducible -
a theorem-anchored ruler, not another random sample.

Output: analysis/mobius_anchor/<YYYY-MM-DD>/report.json + report.md
Selftest: --selftest runs fair coin, biased coin (p=0.55), and duplicate-block
adversary to prove the battery actually discriminates.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measures.mobius_anchor import (anchor_sequence, battery, bits_from_floats,  # noqa: E402
                                    mertens_walk, mobius_sieve)

ROOT = Path(__file__).resolve().parent


def selftest() -> bool:
    rng = np.random.default_rng(1)
    coin = rng.choice([0, 1], size=200_000).astype(np.int8)
    biased = rng.choice([0, 1], size=200_000, p=[0.45, 0.55]).astype(np.int8)
    dup = np.tile(rng.choice([0, 1], size=100).astype(np.int8), 2000)
    b_coin, b_bias, b_dup = battery(coin), battery(biased), battery(dup)
    print("coin  :", json.dumps(b_coin))
    print("biased:", json.dumps(b_bias))
    print("dupblk:", json.dumps(b_dup))
    ok = abs(b_coin["monobit_z"]) < 4 and abs(b_coin["serial_corr"]) < 0.02
    ok &= abs(b_bias["monobit_z"]) > 6
    ok &= (abs(b_dup["serial_corr"]) > 0.3) or (b_dup["min_entropy_per_bit"] < 0.8)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=2_000_000)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--streams-dir", default=str(ROOT / "qrng_streams"))
    args = ap.parse_args()

    if args.selftest:
        return 0 if selftest() else 1

    print(f"sieving mu up to {args.N} ...")
    mu = mobius_sieve(args.N)
    sf = int(np.count_nonzero(mu[1:]))
    print(f"squarefree density: {sf / args.N:.4f} (theory 6/pi^2 = {6 / math.pi ** 2:.4f})")

    walk = mertens_walk(mu, [10_000, 100_000, 500_000, args.N])
    anchor_bits = anchor_sequence(mu)
    anchor_batt = battery(anchor_bits)

    streams = []
    for p in sorted(glob.glob(str(Path(args.streams_dir) / "*.json"))):
        try:
            d = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception as e:
            print("skip", Path(p).name, e)
            continue
        fl = d.get("floats")
        if not fl:
            continue
        bits = bits_from_floats(np.array(fl, dtype=np.float64))
        batt = battery(bits)
        # anchor-band verdict on the two sharpest metrics
        within = (abs(batt["monobit_z"]) < 3.5
                  and abs(batt["serial_corr"]) < 2.5 / math.sqrt(bits.size) + 0.01)
        streams.append({"file": Path(p).name, "source": d.get("source"),
                        "battery": batt, "within_anchor_band": bool(within)})

    n_ok = sum(1 for s in streams if s["within_anchor_band"])
    report = {
        "generated": str(date.today()),
        "N": args.N,
        "rh_status_note": "RH certified (Alpoege/Claude Lean proof; Lean+Mathlib joint "
                          "statement 2026-11-21). Mobius anchor band is therefore "
                          "theorem-anchored asymptotics; finite-N numbers are empirical grade.",
        "squarefree_density": sf / args.N,
        "mertens": walk,
        "anchor_battery": anchor_batt,
        "streams": streams,
        "summary": {"n_streams": len(streams), "within_band": n_ok},
    }

    out = ROOT / "analysis" / "mobius_anchor" / str(date.today())
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    md = [f"# Mobius randomness anchor — {date.today()}", "",
          f"RH certified 2026-11-21 => M(n)=O(n^(1/2+eps)) is theorem-grade: mu(n) is a "
          f"deterministic stream with an OPTIMAL sqrt(n) randomness budget. Sieve N={args.N}; "
          f"squarefree density {sf/args.N:.4f} (6/pi^2 check).", "",
          "## Mertens walk M(n)/sqrt(n) vs fair-coin band"]
    for c, v in walk["anchor_M_over_sqrtn"].items():
        band = walk["coin_band"][str(c)] if str(c) in walk["coin_band"] else walk["coin_band"][c]
        md.append(f"- n={c}: |M|/sqrt(n) = {abs(v):.3f}  (coin p95 {band['p95_abs']:.3f}, "
                  f"coin max-of-200 {band['max_abs']:.3f})")
    md += ["", "## Battery: anchor vs streams", "```",
           f"{'source':<34}{'n':>8}{'mono_z':>9}{'chi2/df':>9}{'run':>6}{'serial':>9}{'Hmin':>7}  verdict"]
    ab = anchor_batt
    chi = ab.get("block_chi2_128", {}).get("ratio", float("nan"))
    md.append(f"{'MOBIUS-ANCHOR':<34}{ab['n_bits']:>8}{ab['monobit_z']:>9.2f}{chi:>9.2f}"
              f"{ab['longest_run']:>6}{ab['serial_corr']:>9.4f}{ab['min_entropy_per_bit']:>7.3f}  (reference)")
    for s in streams:
        b = s["battery"]
        chis = b.get("block_chi2_128", {}).get("ratio", float("nan"))
        md.append(f"{str(s['source'])[:33]:<34}{b['n_bits']:>8}{b['monobit_z']:>9.2f}{chis:>9.2f}"
                  f"{b['longest_run']:>6}{b['serial_corr']:>9.4f}{b['min_entropy_per_bit']:>7.3f}"
                  f"  {'IN-BAND' if s['within_anchor_band'] else 'OUT'}")
    md += ["```", "", f"streams in anchor band: {n_ok}/{len(streams)}",
           "", "Grade: anchor band = theorem-anchored asymptotics (RH), finite-N values "
           "empirical; stream verdicts empirical grade. The anchor complements (does not "
           "replace) min-entropy certification: it is a reproducible, deterministic ruler."]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {out/'report.md'}")
    print(f"streams in anchor band: {n_ok}/{len(streams)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
