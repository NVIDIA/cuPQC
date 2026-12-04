# Jetson Xavier NX (sm_72) GPU PQC — Proof-of-Concept Checklist

Status: planning document. Nothing here is implemented yet.
Last researched: 2026-12-04. Revision 2 (scope and priorities decided — see §0).

## Why a full rewrite is required (verified)

The NVIDIA cuPQC SDK cannot run on Jetson Xavier NX, and nothing from it can be recompiled for it:

1. **No sm_72 device code.** Every object in `libcupqc-{pk,hash,ntt,bigint}.a` (SDK 0.6.0 aarch64, 510 objects) carries device code only as LTO-IR (fatbin kind 8) for sm_80, sm_86, sm_89, sm_90. No SASS, no PTX. LTO-IR cannot be linked for an older architecture.
2. **Toolchain ceiling.** cuPQC requires CUDA ≥ 12.8. Xavier's last line is JetPack 5.1.x (CUDA 11.4); the CUDA for Tegra App Note, Table 6, allows the CUDA Upgrade Package only up to **12.2** on JetPack 5.x. JetPack 6+ does not support Xavier. CUDA 13.0 removed Volta.
3. **Source is closed and the license forbids extraction.** The SDK license prohibits reverse engineering, decompiling, or attempting to obtain source. The headers are proprietary.

Therefore: **independent CUDA implementation targeting sm_72, written from the public standards and permissively licensed references.** The example programs in this repo must also be rewritten against the new API.

## 0. Decisions (resolved)

| Question | Decision | Consequence for this plan |
|---|---|---|
| Scope | **All tracks**, delivered **easy → hard** | Milestones M3–M10 below, in difficulty order |
| Project type | **Proof of concept / MVP** | Optimize for "working and correct on sm_72" first, speed second, hardening last |
| Threat model | **Not a priority for PoC** | Side-channel hardening moved to §6 "Deferred hardening"; only cheap hygiene items kept in-line |
| FIPS 140-3 | **Not required** | No validation work; ACVP vectors kept purely as correctness tests |
| Go/no-go benchmark | **Not a gate** — goal is GPU acceleration on the Xavier | CPU baseline kept as a *measurement* (M2) so "accelerated" can be quantified; never blocks work |
| "Compatibility" | Assumed: **standards-compatible outputs** (bit-exact vs FIPS / NIST vectors) **required**; **API shaped like cuPQC's usage pattern** (one block per op, workspace, batch) but own names/headers | Avoids cloning NVIDIA's proprietary headers. ☐ Owner to confirm, or request strict API compatibility (needs legal check) |

### Difficulty ranking (easy → hard) and why

| Rank | Track | Size (rough guess) | Depends on | Why this position |
|---|---|---|---|---|
| 1 | SHA-2 | S | — | Pure 32/64-bit word ops, tiny state, decades of vectors |
| 2 | Keccak / SHA-3 / SHAKE | S | — | Simple permutation; XOF interface slightly more work. **Unlocks ML-KEM & ML-DSA** |
| 3 | Poseidon2 (BabyBear / KoalaBear) | S–M | — | Easy arithmetic; the risk is pinning exact constants/variants |
| 4 | Merkle trees | M | 1–3 | Multi-kernel orchestration, memory planning, proofs |
| 5 | ML-KEM 512/768/1024 | M–L | 2 | Small NTT (q = 3329), clear spec, ACVP vectors |
| 6 | Generic NTT (2^2…2^24, any prime) | M–L | — | Large staged transforms, multiple precisions, global-memory passes |
| 7 | ML-DSA 44/65/87 | L | 2 | Rejection loop, many encodings, matrix too big for shared memory at level 87 |
| 8 | BigInt (32…4096 bit, TPI 1…32) | L–XL | — | Huge configuration matrix; cuPQC ships 492 width/TPI builds |

Note: ranks 5 and 6 are close; ML-KEM goes first because it is the core PQC deliverable.

## Inventory — what the cuPQC API covers (target surface)

| Library | Feature | Variants in cuPQC 0.6.0 | Example in this repo to re-create |
|---|---|---|---|
| Hash | SHA-2 | 224, 256, 384, 512, 512/224, 512/256 | `examples/hash/example_sha2.cu` |
| Hash | SHA-3 / SHAKE | SHA3-224/256/384/512, SHAKE128/256 | `examples/hash/example_sha3.cu` |
| Hash | Poseidon2 | BabyBear & KoalaBear × width 16/24 × capacity 8, plus `*Default` variants (8 total) | `examples/hash/example_poseidon2.cu` |
| Hash | Merkle | N = 2…2^20 single-block; 2^22 multi-block; leaf, tree, subtree, proof, verify | `example_merkle.cu`, `example_merkle_multi_block.cu`, `applications/merkle_proof_poseidon2_bb/merkle_proof.cu` |
| PK | ML-KEM (FIPS 203) | 512/768/1024 × KeyGen, Encaps, Decaps | `examples/public_key/example_ml_kem.cu` |
| NTT | Forward/inverse | any prime, 2^2…2^24, BabyBear/KoalaBear roots, staged `SubSize<M>`, 16/32/64-bit | `examples/ntt/example_ntt.cu`, `example_staged_ntt.cu` |
| PK | ML-DSA (FIPS 204) | 44/65/87 × KeyGen, Sign, Verify; context string; internal API | `examples/public_key/example_ml_dsa.cu` |
| BigInt | Multi-precision | 32…4096 bit; Thread / Warp (TPI 1…32); add, mul, mod, Barrett, Montgomery, modinv, div | `examples/bigint/example_bigint_{add,addmulmod,pihex}.cu` |
| Host | C batch API | `cupqcKem*`, `cupqcDss*` | (none) |

---

## Milestones

Each component milestone (M3–M10) has the same **exit criteria**:
- [ ] Builds for `sm_72` with CUDA 11.4 (and 12.2 if installed); no sm_80+ features (§5).
- [ ] Passes all listed test vectors **on the Xavier NX GPU**.
- [ ] Differential test vs host oracle: ≥ 10^5 random cases, batch sizes 1, 7, 64, 1000, max.
- [ ] `compute-sanitizer` memcheck + racecheck clean.
- [ ] Benchmark recorded (ops/s, p50/p99 latency, end-to-end and kernel-only) next to the M2 CPU baseline.
- [ ] Corresponding example program from the inventory re-created and running.

### M0 — Platform bring-up (Xavier NX)
- [ ] Confirm JetPack 5.1.x / L4T r35.x; log `cat /etc/nv_tegra_release`, `nvcc --version`, `gcc --version`.
- [ ] CUDA: use bundled **11.4** (default). Install CUDA Upgrade Package ≤ **12.2** only if a needed feature requires it. Never ≥ 12.3.
- [ ] Confirm nvcc C++17 builds with host GCC (Ubuntu 20.04 → GCC 9).
- [ ] Build and run CUDA `deviceQuery`; record: 6 SMs, 64 cores/SM, 48 KiB static shared/block, 65 536 regs/block, 2048 threads/SM.
- [ ] Query and record `cudaDevAttrMaxSharedMemoryPerBlockOptin` (do not assume the opt-in limit).
- [ ] Fix benchmark conditions: `sudo nvpmodel -m <mode>` (record which), `sudo jetson_clocks`, fan on; log `tegrastats` during runs.
- [ ] Storage check: toolkit + vectors + build outputs (≥ 2 GB free).
- [ ] Decide build host: native on NX (simple) vs x86 cross-compile with matching aarch64-Jetson CUDA (faster). Recommend native for PoC.

### M1 — Repository skeleton, build, test harness
- [ ] New tree, e.g. `xpqc/` (`include/`, `src/`, `tests/`, `bench/`, `examples/`, `third_party/`), with its own LICENSE + THIRD_PARTY_NOTICES.
- [ ] CMake ≥ 3.20, `CMAKE_CUDA_ARCHITECTURES=72-real` (+ `compute_72` PTX optional), `-std=c++17 -O3 -lineinfo`, `-Xptxas -v` logged in CI. No `-arch=native`, no `--use_fast_math`.
- [ ] Common runtime pieces (mirroring cuPQC's usage pattern, own names):
  - [ ] `make_workspace<Op>(batch)` / `destroy_workspace` equivalents.
  - [ ] Host entropy helper using `getrandom(2)` → device buffer (also the deterministic-entropy hook for tests).
  - [ ] `CUDA_CHECK` error macro and a small public error enum.
  - [ ] Batch launcher helper: grid = batch, block = op-specific thread count.
- [ ] Test harness: vector loader (ACVP JSON + NIST `.rsp`), differential tester (GPU vs host oracle), CTest integration.
- [ ] Benchmark harness: batch sweep, CUDA events for kernel time, wall clock for end-to-end, CSV output with toolchain + nvpmodel + clocks in the header.
- [ ] CI on x86 (no GPU): compile-only for sm_72 with CUDA 11.4 and 12.2, run host-oracle unit tests, grep for forbidden sm_80+ intrinsics. GPU tests run on the NX (script or self-hosted runner).

### M2 — Host oracles & CPU baseline (measurement, not a gate)
- [ ] Vendor host references (confirm each LICENSE first):
  - [ ] **mlkem-native** and **mldsa-native** (pq-code-package; Apache-2.0 / ISC / MIT) — FIPS 203/204, portable C, AArch64 NEON backend.
  - [ ] Small FIPS 180-4 SHA-2 and FIPS 202 Keccak reference in C (or from the above's FIPS-202 code).
  - [ ] Poseidon2 reference for the exact parameters chosen (Plonky3 / HorizenLabs, Apache-2.0/MIT).
  - [ ] GMP (host) for BigInt oracle; simple CPU NTT for NTT oracle.
- [ ] Download test vectors:
  - [ ] NIST ACVP-Server `gen-val/json-files`: ML-KEM keyGen + encapDecap, ML-DSA keyGen + sigGen + sigVer (final FIPS 203/204 revisions only; NIST warns draft-era vectors exist).
  - [ ] NIST CAVP SHA-2 and SHA-3/SHAKE vectors (short, long, Monte Carlo).
  - [ ] Poseidon2 vectors from the reference you pin in M5.
- [ ] CPU baseline on the NX (same power mode as GPU runs): mlkem-native / mldsa-native NEON, SHA-2/SHA-3, Poseidon2 — single-core and 6-core throughput. This is the denominator for every "Nx speed-up" claim.

### M3 — SHA-2 (rank 1, easiest)
- [ ] `__device__` SHA-256 compression (32-bit) and SHA-512 compression (64-bit; on Volta, 64-bit add/rotate compile to 32-bit pairs — fine).
- [ ] Variants: 224, 256, 384, 512, 512/224, 512/256 (IVs + truncation).
- [ ] Incremental API per thread: reset / update / finalize / digest (same shape as cuPQC's).
- [ ] Batched kernel: one thread per message (PoC); optional later: one warp per long message.
- [ ] Vectors: NIST CAVP short/long/Monte Carlo for every variant.
- [ ] Re-create `example_sha2`.

### M4 — Keccak / SHA-3 / SHAKE (rank 2)
- [ ] `__device__` Keccak-f[1600], one thread per state (PoC). Benchmark native 64-bit lanes vs 32-bit bit-interleaved on sm_72; keep the faster.
- [ ] Sponge with absorb/squeeze; SHA3-224/256/384/512 (pad `0x06`), SHAKE128/256 (pad `0x1F`), arbitrary output length, multi-squeeze.
- [ ] Incremental API matching M3's shape.
- [ ] Vectors: NIST SHA-3/SHAKE (0-length, rate-boundary lengths, long, Monte Carlo, variable output).
- [ ] Expose as an internal building block for M7 and M9 (SHAKE128 stream for matrix sampling, SHAKE256 for PRF/CBD).
- [ ] Re-create `example_sha3`.

### M5 — Poseidon2 (rank 3)
- [ ] **Pin parameters before coding:** BabyBear p = 2^31 − 2^27 + 1, KoalaBear p = 2^31 − 2^24 + 1; widths 16 and 24; capacity 8; S-box degree (BabyBear x^7, KoalaBear x^3 — verify against chosen reference); full/partial round counts; round constants; external 4×4 MDS (cuPQC docs show BabyBear `[5 7 1 3; 4 6 1 1; 1 3 5 7; 1 1 4 6]`, KoalaBear `[2 3 1 1]` circulant); internal diagonal.
- [ ] `*Default` variants (BBD / KBD): **semantics not found in the cuPQC docs reviewed.** For PoC, implement the non-Default variants from a public reference; treat Default as open. If cuPQC bit-compatibility is ever required, get reference outputs by running cuPQC (as licensed) on any Ampere+ GPU.
- [ ] Take constants from the permissively licensed reference (Plonky3 / HorizenLabs), not from NVIDIA's doc tables.
- [ ] 31-bit Montgomery arithmetic (`__umulhi` + 32-bit IMAD), sponge over `uint32_t`.
- [ ] Vectors: from the pinned reference; differential vs host oracle.
- [ ] Re-create `example_poseidon2`.

### M6 — Merkle trees (rank 4)
- [ ] Generic over hash (M3/M4/M5) and element type (`uint8_t`, `uint32_t`).
- [ ] Leaf creation, level-by-level tree build: single block for small N; multi-kernel / subtree approach up to 2^20 and 2^22.
- [ ] Define and document node layout, ordering, and serialization (needed for proofs and any interop).
- [ ] Proof generation and verification.
- [ ] Memory budget: 2^22 leaves × 32 B = 128 MiB leaves + ~128 MiB internal nodes; check against total NX RAM in use.
- [ ] Re-create `example_merkle`, `example_merkle_multi_block`, and `applications/merkle_proof_poseidon2_bb` (end-to-end acceptance test).

### M7 — ML-KEM, FIPS 203 (rank 5)
- [ ] **Step 1 — fastest correct path:** compile mlkem-native's portable C as `__device__` code, **one thread per operation**. Pass ACVP vectors. This alone is a working GPU ML-KEM on Xavier.
- [ ] **Step 2 — block-cooperative path** (the real acceleration, matching cuPQC's one-block-per-op model):
  - [ ] NTT / inverse NTT, n = 256, q = 3329, primitive 256th root of unity ζ = 17; Montgomery/Barrett in 16/32-bit; bit-exact with FIPS 203 Alg. 9/10. One warp (or more) per polynomial.
  - [ ] SampleNTT (SHAKE128 rejection sampling of Â), SamplePolyCBD_η (η = 2, 3).
  - [ ] ByteEncode/Decode, Compress/Decompress (use multiply-shift, not division — correct *and* faster on GPU).
  - [ ] K-PKE KeyGen/Encrypt/Decrypt → ML-KEM KeyGen(d, z), Encaps(m), Decaps with implicit rejection.
  - [ ] Input checks per FIPS 203 §7.2/§7.3 (cheap; needed for vector pass-rate anyway).
  - [ ] Parameter sets 512, 768, 1024 via templates.
  - [ ] Thread count per block: start at 128 (cuPQC example default), tune.
- [ ] Keep Step 1 as an on-device oracle for Step 2.
- [ ] Vectors: ACVP keyGen + encapDecap, all three sets; negative tests (corrupted ciphertext → implicit-rejection key).
- [ ] Re-create `example_ml_kem`.

### M8 — Generic NTT (rank 6)
- [ ] Single-pass NTT in shared memory for sizes that fit (48 KiB → 2^13 × 32-bit or 2^12 × 64-bit per block, less with twiddles).
- [ ] Staged two-pass (`SubSize<M>`-like) through global memory for up to 2^24 (64 MiB per 32-bit transform).
- [ ] Precisions 16/32/64-bit; arbitrary prime + root input; built-in BabyBear/KoalaBear roots; twiddle precomputation.
- [ ] Prefer 31-bit fields first (64-bit modmul is multi-instruction on Volta).
- [ ] Design reference: sppark NTT (Apache-2.0, "Volta+") — check per-file license before reuse.
- [ ] Tests: round-trip, vs CPU NTT oracle, convolution check (NTT-multiply vs schoolbook).
- [ ] Re-create `example_ntt`, `example_staged_ntt`.

### M9 — ML-DSA, FIPS 204 (rank 7)
- [ ] **Step 1:** mldsa-native portable C as `__device__`, one thread per op; pass ACVP vectors.
- [ ] **Step 2 — block-cooperative:**
  - [ ] NTT n = 256, q = 8 380 417, primitive 512th root of unity ζ = 1753, 32-bit Montgomery.
  - [ ] ExpandA (SHAKE128), ExpandS / ExpandMask (SHAKE256), SampleInBall, Power2Round, Decompose, HighBits/LowBits, MakeHint/UseHint, packing.
  - [ ] KeyGen, Sign (rejection loop), Verify; parameter sets 44/65/87.
  - [ ] Matrix A: level 87 is 8×7 polys × 256 × 4 B = 56 KiB > 48 KiB shared → stream rows or keep in workspace (global).
  - [ ] Rejection loop: each block loops independently; measure batch tail latency (slowest signer sets batch time).
  - [ ] Pure ML-DSA with context string (0–255 B) + internal API (needed for ACVP). Hedged signing by default, deterministic mode for tests. HashML-DSA: out of scope for PoC (not in cuPQC 0.6.0 either).
- [ ] Vectors: ACVP keyGen, sigGen, sigVer for 44/65/87; negative tests (bad signature, wrong context).
- [ ] Re-create `example_ml_dsa`.

### M10 — BigInt (rank 8, hardest)
- [ ] PoC scope: only widths used by the examples first — 64, 256, 320, 384, 1024 bits.
- [ ] Thread-level (TPI = 1): add/sub, mul (schoolbook), Montgomery & Barrett modmul, modexp, modinv, div/rem.
- [ ] Warp-cooperative TPI = 4 (needed by `example_bigint_add`), then generalize TPI 2…32 if time permits.
- [ ] Oracle: GMP on host; randomized differential tests per width.
- [ ] Re-create `example_bigint_add`, `example_bigint_addmulmod`, `example_bigint_pihex`.

### M11 — PoC wrap-up
- [ ] Host batch C API for ML-KEM and ML-DSA (like `cupqcKemKeypair(plan, pk, sk, batch)`), own names.
- [ ] One results table: every primitive × parameter set × batch size, GPU vs CPU baseline (M2), ops/s and ops/J.
- [ ] Short report: what was accelerated, by how much, at what batch size the GPU overtakes the CPU, and what limits it on 6 SMs.
- [ ] README for the PoC: build, run, results, "not hardened / not FIPS-validated / not derived from NVIDIA cuPQC".

---

## 5. Volta (sm_72) rules — apply in every milestone

- [ ] **Forbidden (sm_80+):** `cp.async` / hardware `memcpy_async`, `__reduce_*_sync`, async barriers / TMA, BF16 / TF32. CI greps for them.
- [ ] **Independent thread scheduling:** only `*_sync` warp intrinsics with explicit masks; `__syncwarp()` wherever warp-synchronous code is assumed.
- [ ] **Shared memory:** design to 48 KiB static per block; larger needs `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)` up to the queried opt-in limit.
- [ ] **Integer math:** 32-bit IMAD is native; 64-bit multiply is several instructions. Prefer 16/32-bit Montgomery/Barrett (q = 3329, q = 8 380 417, 31-bit fields).
- [ ] **Occupancy:** only 6 SMs. Size batches with `cudaOccupancyMaxActiveBlocksPerMultiprocessor`; small batches will lose to the CPU — report the crossover point.
- [ ] **Registers:** watch spills in `-Xptxas -v` output.
- [ ] **Unified DRAM (Tegra):** compare explicit `cudaMemcpy` vs `cudaHostAlloc(..., cudaHostAllocMapped)` / managed memory per buffer; Xavier (CC ≥ 7.2) is I/O coherent per the CUDA for Tegra App Note — measure which is faster.
- [ ] **Streams:** batch submission on streams; no `cudaDeviceSynchronize` inside library calls.
- [ ] **Power/thermal:** all numbers at a recorded `nvpmodel` mode with `jetson_clocks`; discard runs with throttling in `tegrastats`.

## 6. Security — PoC hygiene (cheap, do anyway) vs deferred hardening

**Keep in the PoC (near-zero cost, affects correctness or obvious misuse):**
- [ ] Randomness only from host `getrandom(2)`; never cuRAND / GPU PRNGs for keys, seeds, or signing randomness.
- [ ] ML-KEM implicit rejection implemented as specified (it is part of correctness and the ACVP vectors test it).
- [ ] Compress/decode via multiply-shift, not division (avoids the KyberSlash timing bug and is faster).
- [ ] Bounds checks on all API inputs (lengths, batch × size overflow, context ≤ 255 B).
- [ ] Mark the code "proof of concept — not hardened" in README and headers.

**Deferred to post-PoC (required before any real use):**
- [ ] Threat model (co-located processes; physical access).
- [ ] Constant-time review of all secret paths: no secret-dependent branches (warp divergence), shared-memory indices (bank-conflict timing attacks are demonstrated on Volta-class GPUs), global addresses (coalescing timing), or table lookups; SASS inspection of own binaries; dudect-style timing tests on the NX.
- [ ] Zeroize secret-holding shared memory and workspace before kernel exit / free (LeftoverLocals mitigation guidance).
- [ ] Policy for keys in unified CPU/GPU DRAM.
- [ ] Defined behaviour on mid-batch CUDA errors (no partial secrets returned).
- [ ] Independent review; FIPS 140-3 only if a later product needs it (would require a validated module).

## 7. Licensing rules

- [ ] Use only permissive sources (Apache-2.0 / MIT / ISC / CC0 / BSD); record each in THIRD_PARTY_NOTICES.
- [ ] **cuDilithium is GPL-3.0** — read for ideas only; copying makes the project GPL-3.0.
- [ ] **atpqc-cuda (MIT)** is round-3 Kyber, not FIPS 203 — design reference only.
- [ ] Never copy NVIDIA SDK headers, docs tables, or anything derived from cuPQC binaries.

---

## Sources

- CUDA for Tegra App Note, §7 "CUDA Upgrade Package for Jetson", Table 6 — https://docs.nvidia.com/cuda/cuda-for-tegra-appnote/index.html
- JetPack 5.1.5 release notes (CUDA 11.4.19, Xavier support) — https://docs.nvidia.com/jetson/jetpack/5.1.5/release-notes/index.html
- NVIDIA blog on Volta deprecation (CUDA 12.9) / removal (13.0) — https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers
- Xavier NX deviceQuery (6 SM, 48 KiB smem/block) — https://forums.developer.nvidia.com/t/what-compute-capability-of-jetson-xavier-nx-gpu-is/146241
- cuPQC SDK 0.6.0 aarch64: bundled `docs/introduction/requirements.html`, release notes, Poseidon2 constants pages, LICENSE.txt
- NIST ACVP-Server — https://github.com/usnistgov/ACVP-Server ; ACVP ML-KEM / ML-DSA drafts — https://pages.nist.gov/ACVP/draft-celi-acvp-ml-kem.html , https://pages.nist.gov/ACVP/draft-celi-acvp-ml-dsa.html
- mlkem-native / mldsa-native — https://github.com/pq-code-package/mldsa-native
- pq-crystals/kyber (unmaintained, round 3) — https://github.com/pq-crystals/kyber
- atpqc-cuda (MIT, round-3 Kyber) — https://github.com/tono-satolab/atpqc-cuda ; ePrint 2021/198
- cuDilithium (GPL-3.0) — https://github.com/encryptorion-lab/cuDilithium ; arXiv 2211.12265
- sppark (Apache-2.0) — https://github.com/supranational/sppark
- HorizenLabs poseidon2 — https://github.com/HorizenLabs/poseidon2
- GPU shared-memory bank-conflict timing attack (Jiang et al.) — https://par.nsf.gov/servlets/purl/10095815
- LeftoverLocals (Trail of Bits) — https://blog.trailofbits.com/2024/01/16/leftoverlocals-listening-to-llm-responses-through-leaked-gpu-local-memory/
- wolfSSL PQC on Jetson Orin Nano (CPU reference point) — https://www.wolfssl.com/?p=48705
