# FP64-cert battery — 2026-12-18

- gram lane: **emulated**, exact subset 32x4096 in 9 ms
- streams analyzed: 488 in 1 s
- Bonferroni z threshold: 5.33
- autocorrelation fails: **4**
- median spectral flatness: 0.5622852301869382 (white theory 0.5615)
- Gram pair flags (z>6.0): **0**

## autocorrelation failures
- cipherstoneqber_20260121_204821.json: z=6.9 @lag 1
- cipherstone_stream_20260120_173641.json: z=5.4 @lag 1
- cipherstoneqber_20260123_213830.json: z=5.4 @lag 23
- cipherstoneqber_20260125_093143.json: z=5.3 @lag 1

## Gram pair flags

## fleet health (qrng-fleet schema)

- cipherstone_qbert_raw [hw-uncertified] score 0.54: 4/5 autocorr Bonferroni fail (worst z=6.9 lag 1 in cipherstoneqber_20260121_204821.json); 1/5 SF outside white band [0.46,0.67]
- anu_qrng_vacuum_fluctuation [remote] score 1.0: all lanes pass
- cipherstone_qbert_conditioned [hw-uncertified] score 1.0: all lanes pass
- cpu_hwrng_bcrypt [hw-certified] score 1.0: all lanes pass
- ibm_quantum_superconducting [remote] score 1.0: all lanes pass
- outshift_qrng_api [remote] score 1.0: all lanes pass
- prng_mersenne_twister [csprng-null] score 1.0: all lanes pass
- quantum_hardware_256bit [hw-certified] score 1.0: all lanes pass
