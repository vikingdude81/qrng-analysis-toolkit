---
title: Comparing quantum random sources on the same bench
summary: Notes from building the QRNG Analysis Toolkit — what it actually takes to put IBM Quantum, ANU, Outshift, Cipherstone, and classical control streams side by side.
status: draft
authors: [alexander-bone]
tags: [qrng, entropy, chaos, nist-sp-800-22, reproducibility, quantum]
publishedAt: 2026-09-16
---

Most papers about quantum random number generators (QRNGs) test one source at a
time. They run NIST SP 800-22, the source passes, and that is the end of the
story. The interesting question — *do two "good" QRNGs behave the same way?* —
gets very little airtime, because nobody wants to write the glue code to put
several different APIs and devices on the same bench.

This is a short note about doing exactly that.

## The bench

The [QRNG Analysis Toolkit](https://github.com/vikingdude81/qrng-analysis-toolkit)
is a Python pipeline that pulls bytes from several sources — IBM Quantum
(superconducting qubits), ANU (vacuum fluctuations), Outshift (SPDC photon
pairs), Cipherstone (photonic chip), a CPU hardware RNG, and a Mersenne Twister
baseline — and runs the
same battery of tests on each one:

- A simplified NIST SP 800-22 implementation plus chi-square, K-S, and
  compression checks.
- BiEntropy and Shannon / sample / approximate / permutation entropies.
- Chaos metrics: Hurst exponent, Lyapunov estimates, fractal dimensions.
- Phase-space reconstructions of the byte stream as a 1D time series.
- A small classifier that tries to tell sources apart from their statistics.

The repo ships with ~509,000 samples already collected so you can rerun every
figure without API keys.

## What surprised me

**1. The standard battery is not a tie-breaker.** Most production sources pass
the core battery, and so does a well-seeded Mersenne Twister. (IBM Quantum
output was marginal, and raw, unconditioned Cipherstone M2 output fails, as
expected.) Passing is necessary, not sufficient. That point hits harder when
you see it on your own bench.

**2. Chaos estimates spread.** Hurst exponents and Lyapunov estimates vary
across sources that pass the standard tests. The most likely explanation is
estimator variance at finite N, and the next step is to check that against
shuffled and PRNG baselines. A second pair of eyes would help.

**3. Small-N entropy estimators disagree a lot.** Sample entropy, approximate
entropy, and permutation entropy give meaningfully different rankings of the
same sources when N is small (< 20 windows). The toolkit includes two
experimental hybrid estimators (symbolic dynamics plus wavelet denoising) as an
attempt at this. They have not been independently validated yet.

**4. The classifier is the honest test.** If you cannot train a model to
separate two QRNG streams that both pass NIST, that is the strongest empirical
statement of indistinguishability you are going to get. The pilot in
`inference_framework/` is small, and any separation it finds needs to be
checked for multiple comparisons and collection artefacts (timing, batching,
post-processing) before it means anything.

## What I want from this community

- **Independent reruns** of the cross-source comparison on different hardware.
  The GPU path should agree with the CPU path within numerical tolerance, and I
  would like that confirmed independently.
- **Statistical review** of the BiEntropy implementation and the epiplexity
  estimator. These are the spiciest pieces and deserve adversarial reading.
- **New sources.** If you have access to a QRNG that is not on the list, the
  collector interface is small.

The repo is MIT, the dataset is in-tree, the citation file is filled in. PRs and
issues both welcome.

— Alex
