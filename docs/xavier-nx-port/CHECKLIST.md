# Jetson Xavier NX (sm_72) PQC Port — Project Checklist

Status: planning document. Nothing here is implemented yet.
Last researched: 2026-12-04.

## Why this project exists (the constraint, verified)

The NVIDIA cuPQC SDK cannot run on Jetson Xavier NX. Two independent blockers, each sufficient on its own:

1. **No sm_72 device code.** Every object in `libcupqc-{pk,hash,ntt,bigint}.a` (SDK 0.6.0 aarch64, 510 objects) carries device code only as LTO-IR (fatbin kind 8) for sm_80, sm_86, sm_89, sm_90. No SASS, no PTX. LTO-IR cannot be linked for an older architecture.
2. **Toolchain ceiling.** cuPQC requires CUDA ≥ 12.8. Xavier's last line is JetPack 5.1.x (CUDA 11.4); the CUDA for Tegra App Note, Table 6, allows the CUDA Upgrade Package only up to **12.2** on JetPack 5.x ("12.3 onwards: X"). JetPack 6+ does not support Xavier. CUDA 13.0 removed Volta entirely.

Option chosen: **write an independent CUDA implementation that targets sm_72.**

## What we are replacing — inventory of the cuPQC API surface

Derived from the SDK 0.6.0 public headers and the 13 example/application sources in this repo. Every row is a separate, droppable track (see §0.1).

| Library | Feature | Variants in cuPQC 0.6.0 | Used by examples in this repo |
|---|---|---|---|
| PK | ML-KEM (FIPS 203) | 512 / 768 / 1024 × Keygen, Encaps, Decaps | `examples/public_key/example_ml_kem.cu` (512) |
| PK | ML-DSA (FIPS 204) | 44 / 65 / 87 × Keygen, Sign, Verify; context string; `internal_api` flag | `examples/public_key/example_ml_dsa.cu` |
| Hash | SHA-2 | 224, 256, 384, 512, 512/224, 512/256 | `example_sha2.cu` |
| Hash | SHA-3 / SHAKE | SHA3-224/256/384/512, SHAKE128/256 | `example_sha3.cu` |
| Hash | Poseidon2 | BabyBear & KoalaBear, width 16/24, capacity 8, plus `*Default` variants (8 total) | `example_poseidon2.cu`, Merkle examples, `applications/merkle_proof_poseidon2_bb` |
| Hash | Merkle tree | N = 2 … 2^20 leaves single-block; 2^22 via multi-block subtrees; create leaf, generate tree/subtree, generate proof, verify proof | `example_merkle.cu`, `example_merkle_multi_block.cu`, `merkle_proof.cu` |
| NTT | Forward / inverse NTT | Any prime, lengths 2^2 … 2^24, built-in BabyBear/KoalaBear roots, staged two-pass `SubSize<M>`, 16/32/64-bit precision | `example_ntt.cu`, `example_staged_ntt.cu` |
| BigInt | Multi-precision ints | 32 … 4096 bits; Thread or Warp (TPI 1…32); add/mul/mod, Barrett, Montgomery, modinv, div | `example_bigint_{add,addmulmod,pihex}.cu` |
| Host | C host API | `cupqc_host.h`: `cupqcKem*` / `cupqcDss*` batch calls | not used by examples |
| Infra | Helpers | `make_workspace`, `get_entropy` (reads host `/dev/urandom`), `destroy_workspace`, `release_entropy` | all PK examples |

Execution model to mirror (if kept): **one CUDA block = one cryptographic operation**, batch = grid size, per-op scratch in a global "workspace" buffer plus a block's shared memory.

---

## 0. Decisions required before any code (blocking)

These are owner decisions. Each changes the plan materially.

### 0.1 Scope
- [ ] Choose which tracks are in scope (tick per row of the inventory above). Rough relative size, a guess, not an estimate: Keccak/SHA-2 **S**, Poseidon2 **S–M**, Merkle **M**, ML-KEM **M–L**, ML-DSA **L**, generic NTT **M–L**, BigInt (full width/TPI matrix) **L–XL**.
- [ ] Write down the concrete workload for each in-scope track: operation, parameter set, batch size per call, required ops/s, latency budget.
- [ ] Note: ML-KEM and ML-DSA both depend on the Keccak/SHAKE track. Poseidon2-Merkle depends on Poseidon2. Nothing in PK depends on the generic NTT or BigInt tracks (the PK NTTs are small fixed-size ones).

### 0.2 Threat model
- [ ] Who can run code on the Xavier besides you? (Co-located processes are the GPU side-channel attacker.)
- [ ] Is physical access/power analysis in scope? (If yes, a GPU implementation is the wrong platform; stop and revisit.)
- [ ] Are secret keys allowed to live in GPU-visible memory at all? On Xavier that memory is the same DRAM the CPU uses.

### 0.3 Compliance
- [ ] Do you need FIPS 140-3 validation? A home-grown implementation will **not** be validated; CAVP algorithm testing (ACVP vectors) is necessary but not sufficient. If validation is mandatory, the GPU path can only be an unvalidated accelerator alongside a validated CPU module.
- [ ] Do outputs need to interoperate bit-for-bit with another system (e.g. Plonky3 Poseidon2, cuPQC on an x86 server, a TLS stack)? This pins constants, encodings and API.

### 0.4 API shape
- [ ] Option A: own simple API (C or C++ host batch calls + `__device__` functions). Recommended.
- [ ] Option B: mirror the cuPQC descriptor API (`ML_KEM_512() + Function<…>() + Block()`) so the existing examples compile with an include swap. **Caution:** the SDK headers are under NVIDIA's proprietary license ("Any use, reproduction… without an express license agreement… is strictly prohibited"). Do not copy, paraphrase line-by-line, or derive from them. Mirroring only the public call shape is a legal question — get advice before choosing B.

### 0.5 Licensing of reused code
- [ ] Prefer permissively licensed C references: **mlkem-native** / **mldsa-native** (pq-code-package; Apache-2.0 / ISC / MIT — confirm the LICENSE files), pq-crystals reference (CC0 / Apache-2.0; note round-3 Kyber, unmaintained).
- [ ] **cuDilithium is GPL-3.0** — reading it for ideas is fine; copying code makes your project GPL-3.0. Decide explicitly.
- [ ] **atpqc-cuda (MIT)** is round-3 Kyber, not FIPS 203 — usable as a design reference only; FIPS 203 changed key/ciphertext derivation details.
- [ ] Never use anything derived from the cuPQC binaries. SDK license §: "Reverse engineer, decompile, or disassemble… nor attempt in any other manner to obtain source code" is prohibited.

### 0.6 Go/no-go gate (do this before Phase 2)
- [ ] Benchmark the **CPU** baseline on the actual Xavier NX (6× Carmel ARMv8.2, NEON): mlkem-native and mldsa-native with AArch64 backends (or liboqs), all in-scope parameter sets, single-core and 6-core.
- [ ] Define a kill criterion, e.g. "GPU must beat 6-core CPU throughput by ≥ N× at the target batch size, end to end including transfers and launch." If the CPU already meets the requirement, stop: the GPU path adds side-channel surface and maintenance for nothing.
- [ ] Record power mode (`nvpmodel -q`) and clocks for every number.

---

## 1. Platform & toolchain (Xavier NX)

- [ ] Flash/confirm JetPack 5.1.x (L4T r35.x); record exact versions (`cat /etc/nv_tegra_release`, `nvcc --version`, `dpkg -l | grep nvidia-l4t-core`).
- [ ] Decide CUDA version: stay on bundled **11.4** (default, recommended) or install the CUDA Upgrade Package up to **12.2** (max per App Note Table 6). Do not attempt ≥ 12.3.
- [ ] Confirm nvcc supports C++17 with the host GCC (Ubuntu 20.04 → GCC 9).
- [ ] Run `deviceQuery`; record: 6 SMs, 64 cores/SM, 48 KiB static shared memory per block, 65 536 registers per block, 2048 threads/SM. Query `cudaDevAttrMaxSharedMemoryPerBlockOptin` for the opt-in dynamic shared-memory limit (do not assume it).
- [ ] Decide build location: native on the NX (slow but simple) vs. cross-compile on x86 with the aarch64-Jetson CUDA cross toolkit of the same version.
- [ ] Fix benchmarking conditions: chosen `nvpmodel` mode, `sudo jetson_clocks`, fan policy, ambient; monitor with `tegrastats` for thermal throttling.
- [ ] Storage: SD/NVMe space for toolkit, tests and ACVP JSON (~hundreds of MB).

## 2. Repository skeleton & build

- [ ] Create a new library tree (e.g. `xpqc/`) separate from the NVIDIA examples, with its own LICENSE and THIRD_PARTY_NOTICES for every imported file.
- [ ] CMake ≥ 3.20; `CMAKE_CUDA_ARCHITECTURES=72` (real SASS, `72-real`) plus `compute_72` PTX if you want forward JIT to future boards.
- [ ] Do not use `-arch=native` (the existing Makefiles do); it breaks cross-compilation and CI.
- [ ] Flags: `-O3 -std=c++17 --use_fast_math` **off** for crypto code paths; enable `-lineinfo` for profiling; `-Xptxas -v` in CI to log register/shared usage per kernel.
- [ ] Separate host-only oracle library (plain C/C++) so tests can run on x86 CI without a GPU.
- [ ] CI (no GPU available): compile all kernels for sm_72 with CUDA 11.4 **and** 12.2; run host oracle tests; static checks. Hardware tests run on the NX (self-hosted runner or manual script).
- [ ] Reproducible build script that prints toolchain versions into every test/benchmark log.

## 3. Correctness infrastructure (build before kernels)

- [ ] Host reference oracles: mlkem-native, mldsa-native (portable C backend), a FIPS 180-4 SHA-2 and FIPS 202 Keccak reference, a Poseidon2 reference for the exact constants chosen (§6.E).
- [ ] Test vectors:
  - [ ] NIST ACVP-Server `gen-val/json-files` for ML-KEM (keyGen, encapDecap) and ML-DSA (keyGen, sigGen, sigVer) — **final FIPS 203/204 revisions only** (NIST warns draft-era vectors exist). Confirm folder names when downloading.
  - [ ] NIST CAVP / NIST example vectors for SHA-2, SHA-3, SHAKE (byte- and bit-oriented messages, Monte Carlo).
  - [ ] Wycheproof ML-KEM / ML-DSA vectors if available for the target sets (edge cases, malformed inputs).
  - [ ] Poseidon2 vectors from the ecosystem you must interoperate with (e.g. Plonky3 test vectors for BabyBear/KoalaBear width 16/24).
- [ ] Differential testing harness: random inputs → GPU result vs. host oracle, millions of cases per primitive, all batch sizes including 1, non-multiples of block size, and max batch.
- [ ] Negative tests: corrupted ciphertexts (ML-KEM implicit rejection must return the J(z‖c) value, not an error), invalid signatures, wrong context string, over-long context (> 255 bytes), malformed public keys (FIPS 203 encapsulation-key modulus check), secret-key hash check on decapsulation input.
- [ ] Determinism mode: inject fixed entropy so GPU and CPU outputs match bit-for-bit for keygen/encaps/sign.
- [ ] `compute-sanitizer` (memcheck, racecheck, synccheck, initcheck) clean on every kernel on the NX.

## 4. Volta (sm_72) engineering rules — apply to every kernel

- [ ] **No sm_80+ features:** no `cp.async` / `cuda::memcpy_async` hardware path, no `__reduce_*_sync`, no async-barrier/TMA, no BF16/TF32. Grep for them in CI.
- [ ] **Independent thread scheduling (Volta+):** use only `*_sync` warp intrinsics with explicit masks; add `__syncwarp()` where warp-synchronous code assumed lockstep; never rely on implicit warp convergence.
- [ ] Shared memory: design to the 48 KiB static limit per block; anything larger needs `cudaFuncSetAttribute(…MaxDynamicSharedMemorySize…)` against the queried opt-in limit. ML-DSA-87 matrix A (8×7 polys × 256 × 4 B = 56 KiB) does **not** fit in 48 KiB — stream rows of A or keep it in global/L2.
- [ ] Integer arithmetic: 32-bit IMAD is native; 64-bit multiply is multi-instruction. Prefer 32-bit Montgomery/Barrett: ML-KEM q = 3329 (16-bit lanes), ML-DSA q = 8 380 417 (32-bit with `__umulhi`), BabyBear/KoalaBear 31-bit Montgomery.
- [ ] Occupancy: only 6 SMs. A batch of < ~12–24 blocks leaves the GPU mostly idle; size launches with `cudaOccupancyMaxActiveBlocksPerMultiprocessor` and document the minimum batch where GPU beats CPU.
- [ ] Registers: watch spills (`-Xptxas -v`); 65 536 regs/SM shared by all resident blocks.
- [ ] Memory model on Tegra: CPU and GPU share DRAM. Evaluate `cudaHostAlloc(…Mapped)` / managed memory vs. explicit `cudaMemcpy`; Xavier (CC ≥ 7.2) is I/O coherent per the CUDA for Tegra App Note — measure, don't assume, which is faster for each buffer.
- [ ] Use streams + events for batching; avoid `cudaDeviceSynchronize` in library code.
- [ ] Check every CUDA API return code; define an error enum for the public API.

## 5. Security checklist (GPU-specific)

- [ ] **Entropy:** generate on the host from the OS CSPRNG (`getrandom(2)`), copy to device. Never use cuRAND or any GPU PRNG for keys, nonces, or ML-DSA hedging randomness.
- [ ] **Constant-time on GPU** for all secret-dependent code:
  - [ ] No secret-dependent branches (warp divergence leaks timing).
  - [ ] No secret-dependent shared-memory indices (bank-conflict timing is a demonstrated attack on Volta-class GPUs).
  - [ ] No secret-dependent global-memory addresses (coalescing-unit timing attack).
  - [ ] No table lookups indexed by secrets.
  - [ ] **KyberSlash-class bug:** no variable-time division by q in ML-KEM `Compress`/message decoding — use multiply-and-shift.
  - [ ] ML-KEM decaps: re-encryption comparison and implicit-rejection select must be branch-free (cmov).
  - [ ] ML-DSA: the rejection-loop iteration count is allowed to leak per FIPS 204, but values inside rejected iterations must not.
  - [ ] Verify by inspection of SASS (`cuobjdump -sass` on **your own** binaries) for data-dependent branches in secret paths, plus timing tests (dudect-style) on the NX.
- [ ] **Zeroization:** clear shared memory and workspace that held secrets before kernel exit (Trail of Bits' LeftoverLocals mitigation; NVIDIA was reported not affected in 2024, but earlier research showed cross-process leaks on NVIDIA GPUs). Free = not cleared: memset device buffers holding keys before `cudaFree`.
- [ ] Use `volatile`/compiler-barrier-safe zeroization so nvcc doesn't elide it; verify in SASS.
- [ ] Unified DRAM: treat any GPU-visible buffer as CPU-readable by the same user; restrict process privileges accordingly.
- [ ] Input validation at the API boundary (lengths, parameter-set IDs, batch overflow `batch * size`).
- [ ] Fault behaviour: define what happens on a CUDA error mid-batch (no partial secret outputs returned as valid).
- [ ] Independent review of the constant-time properties before production use.

## 6. Component tracks

Each track has the same exit criteria: passes all vectors in §3, differential-tested against the host oracle, sanitizer-clean, constant-time checks (§5) for secret paths, benchmarked against the CPU baseline (§0.6).

### 6.A Keccak-f[1600] / SHA-3 / SHAKE (foundation for ML-KEM & ML-DSA)
- [ ] `__device__` Keccak-f[1600] permutation: one-thread-per-state baseline; optionally a 25-lane warp-cooperative version.
- [ ] 64-bit lanes as two 32-bit halves (bit-interleaving) vs. native 64-bit — benchmark both on sm_72.
- [ ] Incremental absorb/squeeze API (reset/update/finalize/digest — matches what cuPQC exposes).
- [ ] SHA3-224/256/384/512, SHAKE128/256 arbitrary-length output; domain-separation padding bytes.
- [ ] Batched multi-message kernel for standalone hashing.
- [ ] Vectors: NIST SHA-3 / SHAKE (including 0-length and rate-boundary lengths).

### 6.B SHA-2
- [ ] SHA-256/224 (32-bit words) and SHA-512/384/512-224/512-256 (64-bit words).
- [ ] Incremental API, padding/length encoding (including > 2^32-byte messages if required).
- [ ] Batched kernel; CAVP vectors including Monte Carlo.

### 6.C ML-KEM (FIPS 203)
- [ ] Parameter sets in scope: ☐ 512 ☐ 768 ☐ 1024.
- [ ] NTT / inverse NTT for n = 256, q = 3329 (primitive 256th root of unity ζ = 17), Montgomery/Barrett; matches FIPS 203 Algorithm 9/10 bit-for-bit.
- [ ] SampleNTT (SHAKE128 rejection sampling for matrix Â), SamplePolyCBD_η (η = 2/3).
- [ ] ByteEncode/ByteDecode, Compress/Decompress (constant-time, §5).
- [ ] K-PKE KeyGen/Encrypt/Decrypt; ML-KEM KeyGen (d, z), Encaps (m), Decaps with implicit rejection.
- [ ] Input checks per FIPS 203 §7.2/§7.3.
- [ ] Parallel decomposition: decide threads-per-operation (cuPQC example uses 128 threads/block); e.g. 1 warp per polynomial.
- [ ] Batch API + `__device__` API; deterministic-entropy test hook.
- [ ] ACVP keyGen + encapDecap vectors pass for every set in scope.
- [ ] Baseline path to de-risk: first port mlkem-native's portable C as one-thread-per-op `__device__` code (correct and fast to get working), then replace hot paths with cooperative kernels while keeping it as a test oracle on-device.

### 6.D ML-DSA (FIPS 204)
- [ ] Parameter sets in scope: ☐ 44 ☐ 65 ☐ 87.
- [ ] NTT n = 256, q = 8 380 417 (primitive 512th root of unity ζ = 1753), 32-bit Montgomery.
- [ ] ExpandA (SHAKE128), ExpandS, ExpandMask (SHAKE256), SampleInBall, Power2Round, Decompose, HighBits/LowBits, MakeHint/UseHint, bit packing.
- [ ] KeyGen, Sign (with rejection loop), Verify.
- [ ] Context string (0–255 bytes) for pure ML-DSA; `internal` interface (cuPQC exposes `internal_api`) for ACVP testing.
- [ ] Decide: hedged (default per FIPS 204) vs deterministic signing; HashML-DSA (pre-hash) in or out of scope — note cuPQC 0.6.0 headers show no pre-hash API, and CAVP tests only the internal function.
- [ ] Rejection loop on GPU causes divergence across a batch: design so each block loops independently; measure tail latency of the slowest op per batch.
- [ ] Matrix A size vs 48 KiB shared memory (§4).
- [ ] ACVP keyGen, sigGen, sigVer vectors pass for every set in scope.
- [ ] Same de-risk path as ML-KEM using mldsa-native.

### 6.E Poseidon2 (BabyBear, KoalaBear)
- [ ] **Pin the exact specification first:** fields (BabyBear 2^31 − 2^27 + 1, KoalaBear 2^31 − 2^24 + 1), widths 16/24, capacity 8, S-box degree, number of full/partial rounds, round constants, external 4×4 MDS (cuPQC docs show BabyBear `[5 7 1 3; 4 6 1 1; 1 3 5 7; 1 1 4 6]` and KoalaBear circulant `[2 3 1 1]`), internal diagonal matrix.
- [ ] Determine what the `*Default` (BBD/KBD) variants change — **not found in the documentation reviewed**. If compatibility with cuPQC outputs matters, obtain a reference vector from a machine that can run cuPQC (any Ampere+ GPU) — running the library as licensed is fine; reverse-engineering is not.
- [ ] Get constants from a permissively licensed source (Plonky3 / HorizenLabs poseidon2, Apache-2.0/MIT) — not by copying NVIDIA's doc tables, unless the license permits.
- [ ] 31-bit Montgomery field arithmetic; sponge with absorb/squeeze over `uint32_t`.
- [ ] Vectors from the target ecosystem (§3).

### 6.F Merkle trees
- [ ] Leaf hashing (`create_leaf`), tree generation for N = 2 … 2^20, multi-block subtrees to reach 2^22.
- [ ] Generic over hash (SHA-2/SHA-3/Poseidon2) and element type (`uint8_t`, `uint32_t`).
- [ ] Proof generation and verification; define node ordering/serialization explicitly (interop!).
- [ ] Memory plan: 2^22 leaves × 32 B ≈ 128 MiB leaves + ~same for internal nodes — fits in 8 GB shared DRAM but budget it against everything else running on the NX.
- [ ] Port `applications/merkle_proof_poseidon2_bb` as the acceptance test.

### 6.G Generic NTT (only if needed beyond PK)
- [ ] Arbitrary prime support (16/32/64-bit precision), lengths 2^2 … 2^24, forward/inverse, twiddle generation.
- [ ] Single-pass (fits in shared memory) and staged two-pass (`SubSize<M>`-like) for large N; 2^24 × 4 B = 64 MiB per transform.
- [ ] 64-bit modular multiply cost on Volta — consider 31-bit fields first.
- [ ] Reference: sppark (Apache-2.0, "Volta+") NTT as design reference; verify its license per file.
- [ ] Round-trip and against a CPU NTT oracle.

### 6.H BigInt (only if needed)
- [ ] Narrow the scope: which widths and which operations are actually used? cuPQC ships 492 compiled width/TPI combinations; you almost certainly need a handful.
- [ ] Thread-level (TPI = 1) first; warp-cooperative (TPI 2–32) only if a measured need exists.
- [ ] Add/sub/mul, Montgomery & Barrett modmul, modexp, modinv, division.
- [ ] Constant-time variants if used with secrets (e.g. RSA — the SDK ships an RSA example).
- [ ] Oracle: GMP on host.

## 7. Performance & benchmarking

- [ ] Benchmark harness: ops/s and p50/p99 latency per op vs batch size (1, 6, 12, 48, 256, 1024, 4096 …), end-to-end including H2D/D2H and launch, plus kernel-only.
- [ ] Compare against the CPU baseline from §0.6 at identical power mode; also measure W and ops/J via `tegrastats`.
- [ ] Profile with Nsight Compute / Nsight Systems for Jetson (versions supported by JetPack 5.1.x).
- [ ] Concurrent CPU + GPU split: measure whether running CPU and GPU batches together beats either alone (shared memory bandwidth may limit this).
- [ ] Record thermal throttling events during sustained runs.

## 8. API, integration & packaging

- [ ] Public API documented (sizes, workspace, entropy, error codes, thread-safety, stream semantics).
- [ ] Host batch API (like `cupqcKemKeypair(plan, pk, sk, batch)`) and device API for fused kernels.
- [ ] Port each existing example in `examples/` and `applications/` to the new API as acceptance tests (13 programs; drop those for out-of-scope tracks).
- [ ] Packaging: static lib + headers, CMake config package, version macro.
- [ ] Integration target (e.g. OpenSSL provider / liboqs-style interface / your app) defined and tested.

## 9. Compliance, licensing & documentation

- [ ] THIRD_PARTY_NOTICES lists every imported source with license.
- [ ] Clear statement in README: not FIPS-validated; not derived from NVIDIA cuPQC.
- [ ] Security notes: threat model, constant-time scope, known limitations.
- [ ] Do not redistribute any NVIDIA SDK file.

## 10. Definition of done (per in-scope track)

- [ ] All ACVP/CAVP/ecosystem vectors pass on the Xavier NX.
- [ ] ≥ 10^6 differential random tests pass vs host oracle.
- [ ] compute-sanitizer clean.
- [ ] Constant-time review + timing test completed for secret paths.
- [ ] Benchmark beats the go/no-go threshold from §0.6 — or the track is shipped CPU-only.
- [ ] Documented, packaged, example ported.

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
