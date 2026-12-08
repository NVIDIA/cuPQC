/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cstdlib>
#include <vector>
#include <iostream>

#include <ntt.hpp>
#include <cucheck.hpp>   // CUDA_CHECK: report the failing call and exit

using namespace cupqc;

/*
 * NTT type aliases.
 * Polynomial degree N=1024 over the KoalaBear prime field (p = 2^31 - 2^24 + 1).
 * The operator composition selects algorithm, direction, element precision, and
 * polynomial size at compile time.  No BlockDim<> is given: the library picks
 * the recommended block size, read back as NTT::block_dim for the launches.
 */
constexpr uint32_t NTT_N = 1024;

using ForwardNTT = decltype(Algorithm<algorithm::NTT>()
                            + Direction<nttDirection::FORWARD>()
                            + Precision<uint32_t>()
                            + Size<NTT_N>()
                            + Block());

using InverseNTT = decltype(Algorithm<algorithm::NTT>()
                            + Direction<nttDirection::INVERSE>()
                            + Precision<uint32_t>()
                            + Size<NTT_N>()
                            + Block());

// Host-side modular exponentiation: base^exp mod m.
// Used to compute g^{p-2} mod p = g^{-1} mod p (Fermat's little theorem).
static uint32_t host_modpow(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t result = 1;
    base %= mod;
    while (exp > 0) {
        if (exp & 1) { result = result * base % mod; }
        base = base * base % mod;
        exp >>= 1;
    }
    return static_cast<uint32_t>(result);
}

/*
 * Kernel: generate the twiddle table of one NTT direction, in the Montgomery
 * domain (ready for execute).  Called once per prime/generator pair.
 * Forward twiddles use g; inverse twiddles use g^{-1}.
 */
template<class NTT>
__global__ void make_twiddles_kernel(uint32_t* twiddles, const uint32_t p, const uint32_t g) {
    NTT().make_twiddles(twiddles, p, g);
}

// make_twiddles is grid wide: the threads of any 1D launch share the NTT::TwiddleSize entries. A thread pays about
// 3 log2(TwiddleSize) Montgomery multiplies to reach its first entry, then one per entry, so each gets a few of them.
constexpr unsigned twiddle_threads     = 256;
constexpr unsigned twiddles_per_thread = 16;
template<class NTT>
constexpr unsigned twiddle_blocks() {
    return (NTT::TwiddleSize + twiddle_threads * twiddles_per_thread - 1) / (twiddle_threads * twiddles_per_thread);
}

/*
 * Kernel: run a forward NTT on ForwardNTT::ntts_per_block() consecutive polynomials per CUDA block.
 * blockIdx.x selects the group of polynomials in the batch.
 * The call is fused: it reads the polynomials from global memory, transforms them in registers and
 * writes them back.  The input must be in normal form, every value reduced to [0, p); the output is
 * too (only the twiddle table is in Montgomery form).  The dynamic shared memory
 * (ForwardNTT::shared_memory_size() bytes) is only a work space for the transform.
 * NTT::block_dim is a compile-time constant, so the kernel can declare it with __launch_bounds__.
 */
__global__ void __launch_bounds__(ForwardNTT::block_dim.x) forward_ntt_kernel(uint32_t* polys, const uint32_t* twiddles, const uint32_t p) {
    uint32_t* poly = polys + blockIdx.x * ForwardNTT::ntts_per_block() * ForwardNTT::Size;
    extern __shared__ uint32_t smem[];
    ForwardNTT().execute(poly, twiddles, p, smem);
}

/*
 * Kernel: run an inverse NTT on InverseNTT::ntts_per_block() consecutive polynomials per CUDA block.
 * The inverse NTT normalises its output by N^{-1} mod p, which it computes from p, so no N_inv
 * argument is needed.
 */
__global__ void __launch_bounds__(InverseNTT::block_dim.x) inverse_ntt_kernel(uint32_t* polys, const uint32_t* inv_twiddles, const uint32_t p) {
    uint32_t* poly = polys + blockIdx.x * InverseNTT::ntts_per_block() * InverseNTT::Size;
    extern __shared__ uint32_t smem[];
    InverseNTT().execute(poly, inv_twiddles, p, smem);
}

/*
 * Runs a batched NTT round-trip and verifies INTT(NTT(f)) == f.
 *
 * Twiddle tables are generated once on the device and reused across the
 * entire batch.  Each CUDA block processes NTT::ntts_per_block() consecutive
 * polynomials independently: 1 by default (as here).  See
 * example_ntt_batches_per_block.cu for packing several polynomials per block.
 *
 * Parameters:
 *   batch   - number of polynomials to transform
 *   p       - prime modulus
 *   g       - primitive N-th root of unity mod p  (forward generator)
 *   g_inv   - g^{-1} mod p                        (inverse generator)
 */
bool ntt_round_trip(const unsigned int batch,
                     const uint32_t p,
                     const uint32_t g,
                     const uint32_t g_inv)
{
    constexpr uint32_t N = ForwardNTT::Size;

    /*
     * A block transforms NTT::ntts_per_block() consecutive polynomials, so the device buffer must
     * hold a multiple of ntts_per_block() polynomials.  Round the batch up to the next multiple;
     * the extra (padding) polynomials are zero and are not checked.
     */
    constexpr uint32_t per_block = ForwardNTT::ntts_per_block();
    const unsigned int blocks       = (batch + per_block - 1) / per_block;
    const unsigned int padded_batch = blocks * per_block;

    /*
     * Initialise batch polynomials with values 0, 1, 2, ... (mod p).
     */
    std::vector<uint32_t> h_data(N * padded_batch, 0);
    for (unsigned int b = 0; b < batch; b++) {
        for (uint32_t i = 0; i < N; i++) {
            h_data[b * N + i] = (b * N + i) % p;
        }
    }
    const std::vector<uint32_t> reference = h_data;

    /*
     * Allocate device memory for polynomials and twiddle tables.
     */
    uint32_t* d_data         = nullptr;
    uint32_t* d_twiddles     = nullptr;
    uint32_t* d_inv_twiddles = nullptr;

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_data),         N * padded_batch * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_twiddles),     ForwardNTT::TwiddleSize * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_inv_twiddles), InverseNTT::TwiddleSize * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_data, h_data.data(), N * padded_batch * sizeof(uint32_t), cudaMemcpyHostToDevice));

    /*
     * Generate twiddle tables once — shared across all polynomials in the batch.
     */
    make_twiddles_kernel<ForwardNTT><<<twiddle_blocks<ForwardNTT>(), twiddle_threads>>>(d_twiddles,     p, g);
    CUDA_CHECK(cudaGetLastError());
    make_twiddles_kernel<InverseNTT><<<twiddle_blocks<InverseNTT>(), twiddle_threads>>>(d_inv_twiddles, p, g_inv);
    CUDA_CHECK(cudaGetLastError());

    /*
     * Forward NTT: transform each polynomial into its NTT representation.
     * One CUDA block per ntts_per_block() polynomials; the output is in bit-reversed order.
     * Dynamic shared memory above 48 KB would also need cudaFuncSetAttribute.
     */
    forward_ntt_kernel<<<blocks, ForwardNTT::block_dim, ForwardNTT::shared_memory_size()>>>(d_data, d_twiddles, p);
    CUDA_CHECK(cudaGetLastError());

    /*
     * Inverse NTT: recover the original polynomials (takes the bit-reversed forward output and
     * returns natural order).
     */
    inverse_ntt_kernel<<<blocks, InverseNTT::block_dim, InverseNTT::shared_memory_size()>>>(d_data, d_inv_twiddles, p);
    CUDA_CHECK(cudaGetLastError());

    /*
     * Transfer results back to host.
     */
    CUDA_CHECK(cudaMemcpy(h_data.data(), d_data, N * padded_batch * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_data));
    CUDA_CHECK(cudaFree(d_twiddles));
    CUDA_CHECK(cudaFree(d_inv_twiddles));

    /*
     * Verify: INTT(NTT(f)) == f for every coefficient of every polynomial.
     */
    unsigned int errors = 0;
    for (size_t i = 0; i < static_cast<size_t>(N) * batch; i++) {
        if (h_data[i] != reference[i]) {
            errors++;
        }
    }
    if (errors == 0) {
        std::cout << "Round-trip OK: " << batch << " polynomial(s) of degree " << N << " verified." << std::endl;
        return true;
    }
    std::cout << "Round-trip FAILED: " << errors << " coefficient(s) did not match." << std::endl;
    return false;
}

/*
 * In this example we perform a batched NTT round-trip over the KoalaBear
 * prime field.  The KoalaBear prime p = 2^31 - 2^24 + 1 supports NTT sizes
 * up to 2^24.  Here we use N = 1024 = 2^10.
 *
 * The high-level flow for each polynomial in the batch:
 *   1. Forward NTT  — convert coefficient representation to evaluation form.
 *   2. Inverse NTT  — convert back to coefficient representation.
 *   3. Verify       — confirm the output equals the original input.
 *
 * In a real application the NTT and INTT steps would bracket a pointwise
 * multiplication (i.e. polynomial multiplication via NTT); see
 * example_ntt_batches_per_block.cu.
 */
int main([[maybe_unused]] int argc, [[maybe_unused]] char* argv[]) {
    std::cout << "================================================================\n";
    std::cout << "Number Theoretic Transform (NTT) Example\n";
    std::cout << "================================================================\n\n";

    std::cout << "This example demonstrates a batched NTT round-trip using cuPQC SDK.\n";
    std::cout << "The NTT is the modular-arithmetic analogue of the FFT, and is the\n";
    std::cout << "standard way to turn polynomial multiplication into cheap pointwise\n";
    std::cout << "multiplication for lattice cryptography, FHE, and ZK proof systems.\n\n";
    std::cout << "Configuration: N=" << NTT_N << ", KoalaBear field, block execution\n";
    std::cout << "Layout:        " << ForwardNTT::ntts_per_block() << " polynomial(s) per CUDA block, "
              << ForwardNTT::block_dim.x << " threads (library-chosen)\n\n";

    /*
     * KoalaBear prime: p = 2^31 - 2^24 + 1 = 2130706433.
     * KoalaBear_primitive_root_10 is a primitive 2^10-th root of unity mod p.
     */
    constexpr uint32_t p = cupqc::KoalaBear;
    constexpr uint32_t g = cupqc::KoalaBear_primitive_root_10;

    // g^{-1} mod p = g^{p-2} mod p  (Fermat's little theorem)
    const uint32_t g_inv = host_modpow(g, p - 2, p);
    // N^{-1} mod p is computed by the inverse NTT from p; it is not passed in.

    const unsigned int batch = 8;
    const bool ok = ntt_round_trip(batch, p, g, g_inv);

    std::cout << "\n" << (ok ? "Example completed successfully.\n"
                             : "Example failed.\n");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
