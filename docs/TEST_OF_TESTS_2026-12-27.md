# A test of tests: checking whether our randomness detectors are honest — and running them ~770× faster

**Plain-language version first. Technical detail follows.**

---

## What we did, in plain terms

This toolkit asks one question: *is this stream of numbers genuinely random?*
It answers with a battery of detectors — checks for too many 1s, lumpy
block-counts, runs that are too long, neighbors that are too similar.

But who checks the checkers?

Every detector flags *perfectly good* random data sometimes. That's normal —
it's the price of being alert. The problem is that until now we didn't know
how often each detector cries wolf on our specific stream lengths. So when a
detector said "suspicious," we couldn't say how suspicious, really.

The fix is a **test of tests**: feed each detector millions of known-perfect
random strings, and count how often it cries wolf. Then a real stream's score
can be judged against that measured rate instead of a textbook approximation.

That was always the right thing to do — it was just too slow. Millions of
trials per length, per detector, on CPU: hours to days.

On 2026-12-26 we moved the whole battery onto the GPU (NVIDIA Warp), and —
crucially — first proved the GPU version answers *exactly the same questions*
as the original code (same integer counts digit-for-digit on all 488 archived
streams, float scores agreeing to one part in a billion). Only after that
fidelity proof did we use the speed.

What the speed bought:

- **70 million calibration trials in 92 seconds** (seven stream lengths ×
  10 million trials each).
- **Exact, measured thresholds** instead of approximations: we can now
  resolve probabilities down to 1 in 10 million.
- **A full re-audit of the archive** (488 streams, ~1,950 detector-verdicts)
  against those measured thresholds.

What the re-audit found: the *only* streams that fail at high confidence are
the CipherStone channels we already identified as dead hardware in the
November audit. Nothing else tripped — zero false alarms across 477 healthy
streams, at a confidence level the previous CPU-scale work could not reach.
The detectors look honest, and one independent method has now confirmed a
finding made by another.

---

## Technical detail

### 1. The battery (unchanged measures, GPU implementation)

Per stream, 5-bit quantized: monobit |z|, block chi² (128 blocks), longest
run, lag-1 serial correlation, 5-bit min-entropy from the 32-bin window
histogram. Numpy reference: `measures/mobius_anchor.py`. Warp port:
`measures/warp_battery.py` (one thread per stream or per Monte-Carlo trial;
on-device nulls drawn with a splitmix64 integer hash-RNG so results replay
bit-identically across GPU models).

### 2. Fidelity gate (wb-gate-2026-12-26) — proof before speed

Artifact: `analysis/warp_battery/2026-12-26/warp_battery_report.json`.

- **G1 — integer stats bit-identical** vs the numpy battery on every one of
  488 archived streams (645,632 bits total): ones-count, longest run,
  serial-equal pairs, full 32-bin histogram.
- **G2 — float stats** agree to |Δ| ≤ 1e-9: chi², serial correlation,
  min-entropy-per-bit.
- **G3 — adversarial fixtures still discriminate**: biased (p=0.55) and
  constant streams are caught by monobit/min-entropy in both implementations.

Two real porting bugs were caught *by* the gate (serial-correlation pair
count N vs N−1; histogram bit-order), fixed, and re-gated — the first FAIL
run is kept in the git history as an audit trail.

### 3. Null calibration (test of tests)

Runner: `run_warp_null10m.py`. For each archive-relevant length
N ∈ {232, 1000, 2000, 2100, 3100, 4000, 10000} bits, M = 10,000,000 ideal
Bernoulli(1/2) streams are generated on-device and pushed through the same
Warp battery. The empirical distribution of each statistic under the null
gives **exact finite-N two-sided p-values** (p-floor 1e-7).
Total: 70M trials in **92.4 s** on an RTX 5090.
Artifact: `analysis/warp_battery/2026-12-26/null10m_report.json`.

### 4. Whole-archive verdict

488 streams × 4 p-able stats = 1,946-test pool. Multiplicity control at two
levels: Bonferroni α=0.05 threshold = 2.57e-5, and BH step-up at α=0.10.

Survivors (BH, both methods agree): **10 verdicts on 5 CipherStone-family
streams** (`cipherstone_stream_20260120_*`, `cipherstoneqber_2026012*`) —
longest_run at the p-floor (1e-7) and chi²-ratio (4e-7).
**Zero survivors among the 477 remaining streams.** This independently
re-confirms the November 2026 archive audit (which flagged the same dead
channels by hand) with a completely different, fully calibrated method.

Discipline note: only statistics with a closed-form iid null enter the p-pool.
Screening heuristics in the archive (Hurst, spectral entropy, Lyapunov, etc.)
keep their consecutive-signal + cooldown gates and are never assigned
fabricated p-values.

### 5. Speed ledger (honest in both directions)

| Workload | CPU (numpy) | GPU (Warp) | Factor |
|---|---|---|---|
| MC nulls at N=232 | 5,000 trials in 0.65 s | 1,400,000 trials in 0.237 s | **≈770× scaled** |
| One-pass battery, 488 streams | 0.061 s | 0.566 s | 0.1× (launch-bound) |

The GPU loses on a single small pass and wins massively on anything
Monte-Carlo. That trade is stated here because a performance claim that omits
it isn't a measurement.

### 6. Reproduce

```bash
python run_warp_battery.py     # fidelity gate; one-shot artifact, fail-closed
python run_warp_null10m.py     # 70M-trial calibrated nulls + BH audit
```

Requires `warp-lang` (tested 1.20.1, CUDA 13.x, RTX 5090 and RTX 4070 Ti
families both verified for the kernel path). Commits: `2a2e6ef` (port + gate
+ 200k nulls), `7f7ac33` (10M nulls + full-archive BH audit).

### 7. Limits

- Nulls are Bernoulli(1/2) per length — an *iid-uniform* null, not a
  per-device null. A stream failing these p-values fails "no better than a
  fair coin," which is the right bar for a QRNG claim.
- Archive lengths are fixed; calibration covers exactly those seven N.
  New stream lengths need one extra calibration run (≈13 s per 10M trials).
- The CipherStone result is a detection, not a root cause: which component
  of that hardware died is outside this toolkit's data.
