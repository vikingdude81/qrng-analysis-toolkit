# Who checks the checkers: a GPU-calibrated "test of tests" for QRNG batteries — with an independent re-detection of the CipherStone dead channels

Author: @vikingdude81 · Date: 2026-12-27 · Status: complete

## In plain terms

Randomness audits ask "is this stream genuinely random?" using a battery of
detectors. But every detector flags *perfectly good* random data sometimes —
that's the price of being alert. Without knowing how often each detector
cries wolf **at the specific stream lengths in our archive**, a "suspicious"
verdict doesn't say how suspicious.

The fix is a *test of tests*: run each detector on millions of known-perfect
random strings and measure its actual false-alarm rate. That was always the
right move; it was simply too slow on CPU (millions of trials × several
detectors × several lengths = hours to days).

We ported our open-source battery ([QRNG Analysis
Toolkit](https://github.com/vikingdude81/qrng-analysis-toolkit)) to the GPU
with NVIDIA Warp — **after first proving the GPU version answers exactly the
same questions** as the original code — and the speed moved the cost of a
full calibration from days to **92 seconds** (70 million trials).

Results, in order of importance:

1. **Fidelity before speed.** On all 488 archived streams (645,632 bits),
   the GPU battery reproduces the numpy battery's integer counts
   *digit-for-digit* and its float scores to within one part in a billion;
   deliberately biased and constant test streams are still caught. Two real
   porting bugs were caught by this gate and fixed before any result was
   quoted.
2. **Exact finite-N thresholds.** For seven archive-relevant lengths
   (232–10,000 bits), 10 million ideal-coin streams per length give measured
   null distributions and exact p-values down to 1e-7.
3. **Full-archive re-audit.** 1,946 detector-verdicts, Bonferroni and BH
   multiplicity control: the **only** survivors are five CipherStone-family
   streams (longest-run at the p-floor, chi² next). **Zero** false alarms
   among the 477 other streams.
4. **Independent re-confirmation.** The same CipherStone channels were
   flagged in our November 2026 archive audit by hand, via different
   evidence. Two independent methods now agree on which hardware sources
   died — and on the honesty of the detectors for everything else.

## Performance, honestly stated

- Monte-Carlo nulls: **≈770× scaled speedup** (numpy: 5,000 trials in 0.65 s;
  Warp: 1.4M trials in 0.237 s at the same length; 70M trials across seven
  lengths in 92.4 s on an RTX 5090).
- Single one-pass over the small archive: the GPU is actually **~9× slower**
  (0.57 s vs 0.061 s — launch-bound). The win is Monte-Carlo scaling, not
  every-workload magic; we state the loss so the win means something.
- On-device nulls use an integer hash-RNG (splitmix64), so calibration
  replays bit-identically across GPU models — verified across RTX 5090 and
  RTX 4070 Ti kernel paths.

## Method notes for reviewers

- Battery: monobit |z|, block chi²(128), longest run, lag-1 serial
  correlation, 5-bit min-entropy — same measures as the September 2026
  toolkit submission, new implementation path.
- The null is iid Bernoulli(1/2) per length: the right bar for a QRNG claim
  ("no better than a fair coin"), not a per-device null.
- Multiplicity discipline: only statistics with a closed-form iid null enter
  the p-value pool; exploratory heuristics (Hurst, spectral entropy,
  Lyapunov, …) keep consecutive-signal + cooldown gates and are never
  assigned fabricated p-values.
- Fail-closed artifacts: the fidelity gate refuses to write an artifact on
  FAIL; the first FAIL run (serial-correlation N vs N−1 pair-count bug) is
  preserved in git history as the audit trail.

## Reproduce

```bash
git clone https://github.com/vikingdude81/qrng-analysis-toolkit
cd qrng-analysis-toolkit
python run_warp_battery.py   # fidelity gate (fail-closed)
python run_warp_null10m.py   # 70M-trial calibration + full-archive audit
```

Full write-up with limits section:
[docs/TEST_OF_TESTS_2026-12-27.md](https://github.com/vikingdude81/qrng-analysis-toolkit/blob/main/docs/TEST_OF_TESTS_2026-12-27.md).
Commits: `2a2e6ef`, `7f7ac33`, `fe06ccb`. Artifacts land under
`analysis/warp_battery/2026-12-26/` on run. Requires `warp-lang` (tested
1.20.1).

## Relation to prior entries here

Extends the QRNG Analysis Toolkit project (submitted to the site, Sept 2026)
and the blinded QRNG-vs-PRNG study row (KB PR #2): both depend on knowing the
battery's real false-alarm rate, which this entry now measures rather than
assumes. Complements the FP64 Unlock entry (KB PR #1): same theme — verify
the compute path you are quoting numbers from.
