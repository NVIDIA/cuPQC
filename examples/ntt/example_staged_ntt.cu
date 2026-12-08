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
 * Staged NTT decomposition parameters.
 *
 * A staged NTT splits an N-point NTT into two successive kernel passes around a
 * sub-transform size M that the library picks for (N, Precision) (read it as
 * NTT::SubSize):
 *   K = N / M
 *
 *   Forward pass 1: M independent K-point sub-NTTs on the columns
 *                   (strided groups of K elements, stride M); a block owns
 *                   ForwardNTT::stage_1_columns_per_block() adjacent columns.
 *   Forward pass 2: K independent M-point sub-NTTs on the rows
 *                   (consecutive groups of M elements); a block owns
 *                   ForwardNTT::stage_2_rows_per_block() rows.
 *
 * 32- and 64-bit values of Size 8192 and up are always staged (smaller Sizes
 * and 16-bit values are single block NTTs): each stage's working set is
 * bounded by max(K, M) elements per column / row.
 *
 * Here N = 16384 over the KoalaBear prime field (the library picks M = 256,
 * K = 64, and the block size: no BlockDim<>, launch with NTT::block_dim).
 */
constexpr uint32_t NTT_N = 16384;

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

constexpr uint32_t NTT_M = ForwardNTT::SubSize;    // the library's sub-transform size (256 here)
constexpr uint32_t NTT_K = NTT_N / NTT_M;          // 64

// Host-side modular exponentiation: base^exp mod m.
static uint32_t host_modpow(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t result = 1;
    base %= mod;
    while (exp > 0) {
        if (exp & 1) result = result * base % mod;
        base = base * base % mod;
        exp >>= 1;
    }
    return static_cast<uint32_t>(result);
}

// Twiddle generation (Montgomery domain) — identical to single-stage NTT.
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
 * Staged NTT kernels (forward or inverse, selected by the descriptor).
 *
 * Each call is fused: it reads its columns / rows of the polynomial from global
 * memory, transforms them in registers and writes them back.  data points to
 * the polynomial; blockIdx.x selects the columns / rows of the block.  smem is
 * the dynamic shared memory work space of the stage
 * (NTT::stage_1_shared_memory_size() / NTT::stage_2_shared_memory_size() bytes).
 *
 * The input must be in normal form, every value reduced to [0, p); the output
 * is too (only the twiddle table is in Montgomery form).  stage_2 reads the
 * output written by stage_1.
 */
template<class NTT>
__global__ void __launch_bounds__(NTT::block_dim.x) stage_1_kernel(uint32_t* data, const uint32_t* twiddles, const uint32_t p, const int batch_id) {
    extern __shared__ uint32_t smem[];
    NTT().stage_1_execute(data + batch_id * NTT::Size, twiddles, p, smem);
}

template<class NTT>
__global__ void __launch_bounds__(NTT::block_dim.x) stage_2_kernel(uint32_t* data, const uint32_t* twiddles, const uint32_t p, const int batch_id) {
    extern __shared__ uint32_t smem[];
    NTT().stage_2_execute(data + batch_id * NTT::Size, twiddles, p, smem);
}

/*
 * Runs a batched staged NTT round-trip and verifies INTT(NTT(f)) == f.
 *
 * Twiddle tables are generated once and shared across the entire batch.
 * Each polynomial is transformed by launching four kernels (fwd stage 1,
 * fwd stage 2, inv stage 1, inv stage 2) with a pointer offset for that
 * polynomial.  The staged kernels transform one polynomial per launch, so
 * the batch can be any size.  See example_ntt_fhe.cu for covering many
 * polynomials in one launch with a 2D grid.
 */
bool staged_ntt_round_trip(const unsigned int batch,
                            const uint32_t p,
                            const uint32_t g,
                            const uint32_t g_inv)
{
    constexpr uint32_t N = ForwardNTT::Size;
    constexpr uint32_t M = NTT_M;
    constexpr uint32_t K = NTT_K;

    // Launch grids: a block owns several adjacent columns (or rows) of the polynomial.
    constexpr uint32_t fwd_s1_blocks = M / ForwardNTT::stage_1_columns_per_block();
    constexpr uint32_t fwd_s2_blocks = K / ForwardNTT::stage_2_rows_per_block();
    constexpr uint32_t inv_s1_blocks = K / InverseNTT::stage_1_rows_per_block();
    constexpr uint32_t inv_s2_blocks = M / InverseNTT::stage_2_columns_per_block();

    // Shared-memory sizes (in bytes) differ per stage and per direction.
    constexpr size_t fwd_s1_smem = ForwardNTT::stage_1_shared_memory_size();
    constexpr size_t fwd_s2_smem = ForwardNTT::stage_2_shared_memory_size();
    constexpr size_t inv_s1_smem = InverseNTT::stage_1_shared_memory_size();
    constexpr size_t inv_s2_smem = InverseNTT::stage_2_shared_memory_size();

    // Dynamic shared memory above 48 KB must be opted into per kernel.
    if (fwd_s1_smem > 48 * 1024) CUDA_CHECK(cudaFuncSetAttribute(stage_1_kernel<ForwardNTT>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(fwd_s1_smem)));
    if (fwd_s2_smem > 48 * 1024) CUDA_CHECK(cudaFuncSetAttribute(stage_2_kernel<ForwardNTT>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(fwd_s2_smem)));
    if (inv_s1_smem > 48 * 1024) CUDA_CHECK(cudaFuncSetAttribute(stage_1_kernel<InverseNTT>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(inv_s1_smem)));
    if (inv_s2_smem > 48 * 1024) CUDA_CHECK(cudaFuncSetAttribute(stage_2_kernel<InverseNTT>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(inv_s2_smem)));

    /*
     * Initialise batch polynomials with values 0, 1, 2, ... (mod p).
     */
    std::vector<uint32_t> h_data(N * batch);
    for (unsigned int b = 0; b < batch; b++) {
        for (uint32_t i = 0; i < N; i++) {
            h_data[b * N + i] = (b * N + i) % p;
        }
    }
    const std::vector<uint32_t> reference = h_data;

    /*
     * Allocate device memory.
     */
    uint32_t* d_data         = nullptr;
    uint32_t* d_twiddles     = nullptr;
    uint32_t* d_inv_twiddles = nullptr;

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_data),         N * batch * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_twiddles),     ForwardNTT::TwiddleSize * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_inv_twiddles), InverseNTT::TwiddleSize * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_data, h_data.data(), N * batch * sizeof(uint32_t), cudaMemcpyHostToDevice));

    /*
     * Generate twiddle tables once — same API as single-stage NTT.
     */
    make_twiddles_kernel<ForwardNTT><<<twiddle_blocks<ForwardNTT>(), twiddle_threads>>>(d_twiddles,     p, g);
    CUDA_CHECK(cudaGetLastError());
    make_twiddles_kernel<InverseNTT><<<twiddle_blocks<InverseNTT>(), twiddle_threads>>>(d_inv_twiddles, p, g_inv);
    CUDA_CHECK(cudaGetLastError());

    /*
     * Process each polynomial in the batch.
     *
     * Forward NTT — two kernel launches per polynomial:
     *   stage 1: M / stage_1_columns_per_block() blocks, K-point sub-NTTs on the
     *            M columns (K elements each, stride M).
     *   stage 2: K / stage_2_rows_per_block() blocks, M-point sub-NTTs on the
     *            K rows (M consecutive elements each).  Output is bit-reversed.
     *
     * Inverse NTT — two kernel launches per polynomial (reverse stage ordering):
     *   stage 1: K / stage_1_rows_per_block() blocks, on the rows.
     *   stage 2: M / stage_2_columns_per_block() blocks, on the columns.
     *   Takes the bit-reversed forward output, returns natural order and
     *   applies the 1/N normalisation (N^{-1} mod p is computed from p).
     */
    for (unsigned int batch_id = 0; batch_id < batch; batch_id++) {
        stage_1_kernel<ForwardNTT><<<fwd_s1_blocks, ForwardNTT::block_dim, fwd_s1_smem>>>(d_data, d_twiddles, p, batch_id);
        stage_2_kernel<ForwardNTT><<<fwd_s2_blocks, ForwardNTT::block_dim, fwd_s2_smem>>>(d_data, d_twiddles, p, batch_id);

        stage_1_kernel<InverseNTT><<<inv_s1_blocks, InverseNTT::block_dim, inv_s1_smem>>>(d_data, d_inv_twiddles, p, batch_id);
        stage_2_kernel<InverseNTT><<<inv_s2_blocks, InverseNTT::block_dim, inv_s2_smem>>>(d_data, d_inv_twiddles, p, batch_id);
    }
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_data.data(), d_data, N * batch * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_data));
    CUDA_CHECK(cudaFree(d_twiddles));
    CUDA_CHECK(cudaFree(d_inv_twiddles));

    unsigned int errors = 0;
    for (size_t i = 0; i < reference.size(); i++) {
        if (h_data[i] != reference[i]) errors++;
    }
    if (errors == 0) {
        std::cout << "Round-trip OK: " << batch << " polynomial(s) of degree " << N << " (M=" << M << " K=" << K << ") verified." << std::endl;
        return true;
    }
    std::cout << "Round-trip FAILED: " << errors << " coefficient(s) did not match." << std::endl;
    return false;
}

/*
 * This example demonstrates a batched staged NTT round-trip over the KoalaBear
 * prime field.  The staged API decomposes a large N-point NTT into two passes,
 * keeping each column / row transform to K = N/M or M elements rather than the
 * full N.
 *
 * KoalaBear prime p = 2^31 - 2^24 + 1 supports NTT sizes up to 2^24.
 * Here N = 16384 = 2^14; the library splits it as M = 256, K = 64.
 *
 * In a real application the two forward stages would bracket pointwise
 * operations on the NTT-domain coefficients before the inverse stages.
 */
int main([[maybe_unused]] int argc, [[maybe_unused]] char* argv[]) {
    std::cout << "================================================================\n";
    std::cout << "Staged Number Theoretic Transform (NTT) Example\n";
    std::cout << "================================================================\n\n";

    std::cout << "This example demonstrates a batched staged NTT round-trip using\n";
    std::cout << "cuPQC SDK. A large N-point transform is decomposed into two kernel\n";
    std::cout << "passes around a library-chosen sub-transform size M, so each pass\n";
    std::cout << "only needs max(M, N/M) elements per block instead of the full N.\n";
    std::cout << "This is what makes transforms larger than a single block possible.\n\n";
    std::cout << "Configuration: N=" << NTT_N << ", M=" << NTT_M << ", K=" << NTT_K
              << ", KoalaBear field, block execution\n\n";

    constexpr uint32_t p = cupqc::KoalaBear;                   // KoalaBear prime
    constexpr uint32_t g = cupqc::KoalaBear_primitive_root_14; // primitive 2^14-th root of unity mod p

    const uint32_t g_inv = host_modpow(g, p - 2, p);  // g^{-1} mod p
    // (2^14)^{-1} mod p is computed by the inverse NTT from p; it is not passed in.

    const unsigned int batch = 4;
    const bool ok = staged_ntt_round_trip(batch, p, g, g_inv);

    std::cout << "\n" << (ok ? "Example completed successfully.\n"
                             : "Example failed.\n");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
