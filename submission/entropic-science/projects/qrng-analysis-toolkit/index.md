---
title: QRNG Analysis Toolkit
summary: Open-source pipeline for collecting, comparing, and stress-testing quantum random number generators across hardware sources.
scope: personal
status: draft
owners: [alexander-bone]
repoUrl: https://github.com/vikingdude81/qrng-analysis-toolkit
tags: [qrng, entropy, chaos, nist-sp-800-22, quantum, reproducibility]
publishedAt: 2026-09-16
---

## What it is

The **QRNG Analysis Toolkit** is a Python pipeline for collecting, analysing,
and visualising data from quantum random number generator (QRNG) sources. It
runs the same randomness, entropy, and dynamical-systems measures on every
source, so streams from very different hardware can be compared directly.

It includes **509,000+ pre-collected samples** from eight sources (four quantum,
two classical controls, two experimental). Reviewers can rerun the analyses
without API keys.

## What it produces

- **Randomness tests**: a simplified implementation of the NIST SP 800-22
  battery, plus chi-square, Kolmogorov-Smirnov, serial correlation, compression
  ratio, and Monte Carlo pi checks. For formal compliance, use the official
  NIST suite.
- **Entropy estimates**: Shannon, min-entropy, BiEntropy, and sample,
  approximate, and permutation entropy. Two experimental hybrid estimators,
  SWWE and NSAE, are included for short or non-stationary series.
- **Dynamical-systems measures**: Hurst exponent, Lyapunov estimates,
  correlation dimension, and recurrence quantification.
- **Phase-space reconstructions** and trajectory plots for visual checks.
- **Cross-source comparison reports** covering the quantum sources and the
  classical controls.
- **Classifier pilots** that try to tell sources apart from their statistics.
  They are a check on whether the streams really are indistinguishable.

## Sources currently wired up

| Source | Type | Collector |
|---|---|---|
| IBM Quantum (Qiskit) | Superconducting qubit measurement | `collectors/ibm_quantum_qrng.py` |
| ANU QRNG | Vacuum-fluctuation API | `collectors/collect_all_sources.py` |
| Outshift | SPDC photon-pair API | `collectors/qrng_outshift_client.py` |
| Cipherstone Qbert | Photonic chip | `collectors/collect_cipherstone_stream.py` |
| Seeed XIAO SAMD21 | Hardware RNG over USB serial | `collectors/xiao_serial_source.py` |
| SPDC model | Simulated SPDC source | `collectors/qrng_spdc_source.py` |
| CPU HWRNG | RDRAND / OS hardware RNG (control) | `collectors/cpu_hwrng.py` |
| Mersenne Twister | Deterministic PRNG (control) | built-in baseline |

## Why it exists

Most randomness audits stop at NIST SP 800-22. A pass there shows a stream is
not obviously broken. It does not show that two passing sources behave the same
way. This toolkit treats QRNG output as a time series and adds
information-theoretic and dynamical-systems measures on top of the standard
tests:

- Do sources that pass the standard tests also agree on the other measures?
- Do entropy estimators agree at small sample sizes?
- Can a small classifier separate sources that should be indistinguishable?

Current results in the repo show most production sources passing the core
battery. IBM Quantum output is marginal, and raw, unconditioned Cipherstone M2
output fails, which is expected for that source.

## Scope and limits

Some module names (for example `consciousness_metrics.py`) come from an earlier,
speculative research framing. Those modules compute ordinary signal statistics:
entropy, participation ratio, phase coherence, and a criticality index. The
toolkit does not measure consciousness and makes no claim that consciousness
affects random number generation.

## What state it is in

- Around 40 analysis modules under `analysis/`, `metrics/`, `measures/`, and
  `inference_framework/`, with a pytest suite in `tests/`.
- An optional GPU path in `cuquantum_accelerator/` (CUDA).
- Raw stream data under `data/qrng_streams/` and `qrng_streams/`.
- MIT licensed, with a `CITATION.cff` file.

## What help is wanted

- **New sources**, including public QRNG endpoints not listed above.
- **Statistical review** of the BiEntropy, epiplexity, and hybrid entropy
  estimators, including comparisons against known deterministic and
  pseudo-random baselines.
- **Independent reruns** of the cross-source comparison on other machines,
  including a check that the GPU and CPU paths agree within numerical
  tolerance.
- **Visualisation polish** for the trajectory plots.

## Links

- Repo: <https://github.com/vikingdude81/qrng-analysis-toolkit>
- Cite via `CITATION.cff` in the repo root.
