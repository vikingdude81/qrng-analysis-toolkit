#!/usr/bin/env python3
"""run_fp64_battery.py — FP64-certification lane: spacing battery + fleet Gram
audit + qrng-fleet health report.

Runs three measurement classes over qrng_streams/:
  1. per-stream spacing/structure (autocorr z battery, spectral flatness vs
     exp(-gamma), delay-embedded geometry);
  2. exact-subset Gram cross-correlation audit (pairwise independence,
     no bootstrap);
  3. fleet health report in the qrng-fleet device schema.

On CUDA hosts the Gram lanes run under cuBLAS; set
CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=eager to switch
to tensor-core FP64 emulation (bit-identical on binarized data — verified
across RTX 5090/3060/A2000/A2; see measures/fp64_cert.py docstring).

Output: analysis/fp64_battery/<YYYY-MM-DD>/report.json + report.md +
fleet_health.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time

import numpy as np

from measures.fp64_cert import (
    HAVE_TORCH, SF_IDEAL, bonferroni_z, delay_geometry, fleet_health,
    gram_flags, gram_matrix, load_streams, spacing_stats,
)


def gpu_gram():
    """Returns (gram_delay, gram_pair, mode).

    gram_delay(Y) -> Y^T Y  (p x p feature Gram, the emulation showcase)
    gram_pair(A, B) -> A @ B^T  (stream-stream audit Gram)
    """
    if not HAVE_TORCH:
        return None, None, None
    import torch
    if not torch.cuda.is_available():
        return None, None, None
    mode = ("emulated"
            if os.environ.get("CUBLAS_EMULATE_DOUBLE_PRECISION") == "1"
            else "native")

    def gram_delay(Y):
        t = torch.as_tensor(Y, dtype=torch.float64, device="cuda")
        return (t.t() @ t).cpu().numpy()

    def gram_pair(A, B):
        a = torch.as_tensor(A, dtype=torch.float64, device="cuda")
        b = torch.as_tensor(B, dtype=torch.float64, device="cuda")
        return (a @ b.t()).cpu().numpy()

    return gram_delay, gram_pair, mode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams-dir", default="qrng_streams")
    ap.add_argument("--out-dir", default=None,
                    help="default analysis/fp64_battery/<date>/")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap streams analyzed (0 = all)")
    ap.add_argument("--p", type=int, default=256, help="delay-embedding dim")
    ap.add_argument("--max-lag", type=int, default=2048)
    ap.add_argument("--min-len", type=int, default=128)
    ap.add_argument("--session-L", type=int, default=4096,
                    help="Gram session length (exact subset = k x L)")
    ap.add_argument("--gram-z", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=20261218)
    args = ap.parse_args()

    stamp = dt.date.today().isoformat()
    out_dir = args.out_dir or os.path.join("analysis", "fp64_battery", stamp)
    os.makedirs(out_dir, exist_ok=True)

    gram_delay, gram_pair, mode = gpu_gram()
    print(f"torch={HAVE_TORCH} gram_lane={mode or 'numpy-cpu'}")

    streams = load_streams(args.streams_dir)
    if args.limit:
        streams = streams[: args.limit]
    print(f"streams={len(streams)}")

    rows = []
    t0 = time.perf_counter()
    for s in streams:
        x = np.asarray(s["floats"], dtype=np.float64)
        if x.size < args.min_len:
            continue
        r = spacing_stats(x, args.max_lag)
        r["name"] = s["name"]
        r["source"] = s["source"]
        if r.get("verdict") != "CONSTANT/DEAD":
            r.update(delay_geometry(x, args.p, gram=gram_delay))
        rows.append(r)
    spacing_s = time.perf_counter() - t0

    n_ok = sum(1 for r in rows if "max_abs_z" in r)
    zthr = bonferroni_z(n_ok, args.max_lag)
    fails = sorted((r for r in rows if r.get("max_abs_z", 0) > zthr),
                   key=lambda r: -r["max_abs_z"])
    sfs = sorted(r["spec_flat"] for r in rows if "spec_flat" in r)
    dg = [r for r in rows if "top_share" in r]

    # exact-subset Gram audit: contiguous non-overlapping session_L blocks of
    # every stream (no bootstrap, no resampling; matches the original
    # 157x4096 pool scale with per-stream attribution).
    blocks, names = [], []
    for s in streams:
        fl = s["floats"]
        nb = len(fl) // args.session_L
        for bi in range(nb):
            blocks.append(np.asarray(
                fl[bi * args.session_L:(bi + 1) * args.session_L]))
            names.append(f"{s['name']}#b{bi}")
    X = np.array(blocks)
    X = np.where(X >= 0.5, 1.0, -1.0)  # Rademacher
    t0 = time.perf_counter()
    C = gram_matrix(X, gram_ab=gram_pair)
    gram_ms = (time.perf_counter() - t0) * 1e3
    flags = gram_flags(np.asarray(C), args.session_L, names, args.gram_z)

    health = fleet_health(rows, zthr)

    summary = {
        "date": stamp, "gram_mode": mode or "numpy-cpu",
        "streams": len(rows), "spacing_seconds": round(spacing_s, 1),
        "bonferroni_z": round(zthr, 3),
        "autocorr_fails": [
            {k2: (round(v, 4) if isinstance(v, float) else v)
             for k2, v in r.items() if k2 in ("name", "L", "max_abs_z", "lag")}
            for r in fails[:12]],
        "n_autocorr_fails": len(fails),
        "median_spec_flat": sfs[len(sfs) // 2] if sfs else None,
        "sf_ideal_white": round(SF_IDEAL, 4),
        "gram_exact_rows": int(X.shape[0]), "gram_L": args.session_L,
        "gram_ms": round(gram_ms, 1),
        "gram_pair_flags": flags[:20], "n_gram_pair_flags": len(flags),
        "delay_n": len(dg),
        "delay_pr_over_p_p05": (sorted(r["pr_over_p"] for r in dg)
                                [int(0.05 * len(dg))] if dg else None),
        "delay_top_share_p95": (sorted(r["top_share"] for r in dg)
                                [min(len(dg) - 1, int(0.95 * len(dg)))]
                                if dg else None),
    }

    with open(os.path.join(out_dir, "report.json"), "w") as fh:
        json.dump({"summary": summary, "rows": rows}, fh, indent=1)
    with open(os.path.join(out_dir, "fleet_health.json"), "w") as fh:
        json.dump(health, fh, indent=1)

    lines = [f"# FP64-cert battery — {stamp}", "",
             f"- gram lane: **{mode or 'numpy-cpu'}**, "
             f"exact subset {X.shape[0]}x{args.session_L} in {gram_ms:.0f} ms",
             f"- streams analyzed: {len(rows)} in {spacing_s:.0f} s",
             f"- Bonferroni z threshold: {zthr:.2f}",
             f"- autocorrelation fails: **{len(fails)}**",
             f"- median spectral flatness: "
             f"{summary['median_spec_flat']} (white theory {SF_IDEAL:.4f})",
             f"- Gram pair flags (z>{args.gram_z}): **{len(flags)}**",
             "", "## autocorrelation failures"]
    for r in fails:
        lines.append(f"- {r['name']}: z={r['max_abs_z']:.1f} @lag {r['lag']}")
    lines += ["", "## Gram pair flags"]
    for f in flags:
        lines.append(f"- {f['a']} <-> {f['b']}: corr {f['corr']:.3f} "
                     f"z {f['z']:.1f}")
    lines += ["", "## fleet health (qrng-fleet schema)", ""]
    for h in health:
        lines.append(f"- {h['device_id']} [{h['device_type']}] "
                     f"score {h['health_score']}: {'; '.join(h['flags'])}")
    with open(os.path.join(out_dir, "report.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    print(json.dumps(summary, indent=1, default=str))
    print(f"wrote {out_dir}/report.json report.md fleet_health.json")


if __name__ == "__main__":
    main()
