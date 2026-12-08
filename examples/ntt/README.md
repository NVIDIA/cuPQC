# Number Theoretic Transform Examples

This directory contains examples demonstrating the cuPQC-NTT library, which provides GPU-accelerated cyclic and negacyclic Number Theoretic Transforms. The NTT is the modular-arithmetic analogue of the FFT: it turns polynomial multiplication into cheap pointwise multiplication, which is why it sits on the critical path of lattice-based post-quantum schemes, fully homomorphic encryption, and zero-knowledge proof systems.

**Requires cuPQC SDK 0.6.1 or newer.** The NTT API changed in 0.6.1 and is not source compatible with 0.6.0; see [Migrating from 0.6.0](#migrating-from-060).

## Examples

- **example_ntt.cu** - Batched forward and inverse cyclic NTT round-trip at N=1024
- **example_staged_ntt.cu** - Batched staged round-trip at N=16384, decomposed into two kernel passes around a library-chosen sub-transform size
- **example_ntt_batches_per_block.cu** - Cyclic polynomial multiplication `INTT(NTT(a) * NTT(b))` at N=256, packing 8 polynomials per block with `BatchesPerBlock<8>` in one fused kernel
- **example_ntt_multi_prime.cu** - Negacyclic RNS polynomial multiplication at N=1024, with a different prime and twiddle table for each limb of a block
- **example_ntt_fhe.cu** - FHE-style negacyclic RNS multiplication at N=2^16 with 24 limbs, staged, covering every limb in one launch per stage with a 2D grid

Every example checks its result on the host (round-trip identity or a schoolbook product) and exits non-zero if any coefficient does not match.

## Key Concepts

### Descriptors

An NTT type is composed from operators, in the same style as the other cuPQC libraries:

```cpp
using ForwardNTT = decltype(Algorithm<algorithm::NTT>()
                            + Direction<nttDirection::FORWARD>()
                            + Precision<uint32_t>()
                            + Size<1024>()
                            + Block());
```

`Direction` selects forward or inverse, `Precision` selects the coefficient and modulus width (`uint16_t`, `uint32_t`, or `uint64_t`), `Size<N>` sets the transform length, and `Block()` requests block execution. `BlockDim<>` is optional: the library picks the recommended block size, available as `NTT::block_dim` for the launch.

Optional operators:

- `TransformType<nttTransformType::NEGACYCLIC>()` selects the NTT of the negacyclic ring (modulo `X^N + 1`). The default, `CYCLIC`, is the ring modulo `X^N - 1`.
- `BatchesPerBlock<B>()` makes one block transform `B` consecutive polynomials. Read the count back with `NTT::ntts_per_block()`.
- `Thread()` instead of `Block()` lets each calling thread transform its own polynomial of `Size` 4, 8 or 16.

### Executing a Transform

`execute` takes the global-memory buffer directly and transforms it in place. There are no separate load and store calls. Data goes in and comes out in normal form, every value in `[0, p)`; only the twiddle table is in Montgomery form. The call needs a dynamic shared-memory work space of `NTT::shared_memory_size()` bytes:

```cpp
__global__ void __launch_bounds__(ForwardNTT::block_dim.x)
forward_ntt_kernel(uint32_t* polys, const uint32_t* twiddles, uint32_t p) {
    uint32_t* poly = polys + blockIdx.x * ForwardNTT::ntts_per_block() * ForwardNTT::Size;
    extern __shared__ uint32_t smem[];
    ForwardNTT().execute(poly, twiddles, p, smem);
}

forward_ntt_kernel<<<blocks, ForwardNTT::block_dim, ForwardNTT::shared_memory_size()>>>(d_data, d_twiddles, p);
```

The forward output is in bit-reversed order, and the inverse takes that order and returns natural order. The inverse computes the `N^-1 mod p` normalization from `p` itself.

`NTT::mul(a, b, nttConst)` multiplies two transformed polynomials pointwise, so forward NTT, `mul`, and inverse NTT give the product directly.

### Twiddle Tables

Twiddle factors are generated once on the device with `make_twiddles` and passed to `execute` as is. The table has `NTT::TwiddleSize` entries. `make_twiddles` is grid wide: every thread of the launch calls it and the threads share the table, so it can be generated with as many blocks as needed.

The cyclic forward table uses a primitive N-th root of unity `g`, and the inverse table uses `g^-1 mod p`. The negacyclic NTT takes a primitive 2N-th root `psi` instead (`psi^-1` for the inverse), so its primes must satisfy `p = 1 mod 2N`.

### Several Primes per Block (RNS)

With `BatchesPerBlock<B>` and `B > 1`, `execute` has an overload that takes one prime and one twiddle table per polynomial:

```cpp
NTT().execute(data, twiddles, consts, smem);
```

Polynomial `g` of the block uses `consts[g].p` and the table at `twiddles + g * TwiddleSize`. This matches the residue number system (RNS) layout used by FHE schemes, where a polynomial with large coefficients is stored as several limbs, each modulo its own word-sized prime.

### Staged Transforms

For 32- and 64-bit values, `Size` 8192 and up is always staged: the library splits the transform into two kernel passes around a sub-transform size `M = NTT::SubSize` that it chooses, with `K = N / M`:

- Forward stage 1 runs the `K`-point column transforms, `NTT::stage_1_columns_per_block()` columns per block.
- Forward stage 2 runs the `M`-point row transforms, `NTT::stage_2_rows_per_block()` rows per block.

The inverse reverses the stage ordering. Each stage has its own work-space size, `NTT::stage_1_shared_memory_size()` and `NTT::stage_2_shared_memory_size()`; above 48 KB the kernel must opt in with `cudaFuncSetAttribute`.

### Fields

`BabyBear` and `KoalaBear` are built in, along with precomputed roots named `*_primitive_root_S` for transform sizes `2^S`. Custom primes are supported: below `2^31` for `uint32_t` values and at most 62 bits for `uint64_t` values. The multi-prime and FHE examples search for suitable primes on the host.

## Migrating from 0.6.0

| 0.6.0 | 0.6.1 |
|:------|:------|
| `load` / `load_to_mont`, then `execute(sdata, twiddles, p)`, then `store` / `store_from_mont` | `execute(data, twiddles, p, smem)` on the global-memory buffer |
| `execute(sdata, inv_twiddles, p, N_inv)` | `execute(data, inv_twiddles, p, smem)` (no `N_inv`) |
| `stage_{1,2}_execute(sdata, twiddles, p[, N_inv])` | `stage_{1,2}_execute(data, twiddles, p, smem)` |
| `execute_mont`, `stage_1_execute_to_mont`, `stage_2_execute_from_mont` | `execute` / `stage_{1,2}_execute` with `ntt_const.p` |
| `transform_twiddles_to_mont` | Removed: pass the `make_twiddles` table as is |
| `ntt_shared_workspace_size<...>()` | `NTT::shared_memory_size()`, `NTT::stage_{1,2}_shared_memory_size()` |
| `SubSize<M>` | Removed (compile error): read `NTT::SubSize` |
| `BlockDim<...>` required | Optional: launch with `NTT::block_dim` |
| `make_twiddles` launched `<<<1, 1>>>` | Grid wide: launch with as many blocks as needed |

The staged NTT no longer supports `uint16_t`. See the [release notes](https://docs.nvidia.com/cuda/cupqc/additional/release_notes.html) for the full list.

## Building

```bash
make
```

This will build all examples in the directory. The Makefile expects cuPQC SDK at `/usr/local/cupqc-sdk` or a user-specified path (set `CUPQC_SDK_DIR` environment variable or modify the Makefile).

cuPQC-NTT is a static library linked with LTO (`-dlto -lcupqc-ntt`), built for a specific set of transform sizes. A configuration the type system accepts but the shipped library does not provide compiles cleanly and then fails to link.

## Running

```bash
./example_ntt
./example_staged_ntt
./example_ntt_batches_per_block
./example_ntt_multi_prime
./example_ntt_fhe
```

## Further Reading

- [cuPQC-NTT documentation](https://docs.nvidia.com/cuda/cupqc/libraries/cupqc_ntt/cupqc_ntt_feature.html) - supported transform sizes, prime fields, and the staged decomposition rules
