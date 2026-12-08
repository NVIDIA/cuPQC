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

#include <ntt.hpp>
#include <cucheck.hpp>   // CUDA_CHECK: report the failing call and exit
#include <vector>
#include <iostream>

using namespace cupqc;

/*
 * Several small NTTs per CUDA block, all over ONE prime.
 *
 * BatchesPerBlock<B> makes one block transform B consecutive polynomials. Small transforms (here N = 256) do not
 * have enough work to fill a block on their own; packing B of them into a block keeps the block busy and lets a
 * kernel fuse several steps (forward NTTs, a pointwise product and the inverse NTT) on all B polynomials without
 * leaving the block.
 *
 * No BlockDim<> is given: the library picks the block size for (Size, Precision, BatchesPerBlock), read back as
 * NTT::block_dim; the block then holds B groups of NTT::block_dim.x / B threads, one polynomial per group.
 * All polynomials share one prime and one twiddle table per direction.
 *
 * This example multiplies polynomials in Z_p[X] / (X^N - 1) (the cyclic product) with
 *   c = INTT( NTT(a) * NTT(b) )
 * over the KoalaBear prime, and checks the result against a schoolbook product on the host.
 */
constexpr uint32_t NTT_N = 256;
constexpr uint32_t NTT_B = 8;      // polynomials per block

// No BlockDim<> operator: both directions use the library's default block size, NTT::block_dim.
using ForwardNTT = decltype(Algorithm<algorithm::NTT>()
                            + Direction<nttDirection::FORWARD>()
                            + Precision<uint32_t>()
                            + Size<NTT_N>()
                            + BatchesPerBlock<NTT_B>()
                            + Block());

using InverseNTT = decltype(Algorithm<algorithm::NTT>()
                            + Direction<nttDirection::INVERSE>()
                            + Precision<uint32_t>()
                            + Size<NTT_N>()
                            + BatchesPerBlock<NTT_B>()
                            + Block());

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

// Twiddle table of one direction (Montgomery domain, ready for execute).
template<class NTT>
__global__ void make_twiddles_kernel(uint32_t* twiddles, const uint32_t p, const uint32_t g) {
    NTT().make_twiddles(twiddles, p, g);
}

// make_twiddles is grid wide: the threads of any 1D launch share the NTT::TwiddleSize entries. A thread pays about
// 3 log2(TwiddleSize) Montgomery multiplies to reach its first entry, then one per entry, so each thread gets 16 entries
// to spread that start-up cost; 256 threads is a common block size.
constexpr unsigned twiddle_threads     = 256;
constexpr unsigned twiddles_per_thread = 16;
template<class NTT>
constexpr unsigned twiddle_blocks() {
    return (NTT::TwiddleSize + twiddle_threads * twiddles_per_thread - 1) / (twiddle_threads * twiddles_per_thread);
}

/*
 * Fused kernel: c = INTT(NTT(a) * NTT(b)) for the B polynomials of this block.
 *
 *   1. ForwardNTT().execute on a and on b: each call transforms all B polynomials of the block
 *      (polynomial g of the block is data + g * N).
 *   2. NTT::mul: pointwise product, one polynomial per call, with all threads of the block.
 *   3. InverseNTT().execute on a: all B polynomials again; a now holds the products.
 *
 * The steps hand their results to each other through global memory with a different mapping of threads to
 * values, so they are separated by __syncthreads().
 */
__global__ void __launch_bounds__(ForwardNTT::block_dim.x) poly_mul_kernel(uint32_t* a, uint32_t* b,
                                                                            const uint32_t* twiddles, const uint32_t* inv_twiddles,
                                                                            const uint32_t p) {
    extern __shared__ uint32_t smem[];
    const size_t first = static_cast<size_t>(blockIdx.x) * ForwardNTT::ntts_per_block();
    uint32_t* a_blk = a + first * NTT_N;
    uint32_t* b_blk = b + first * NTT_N;

    ForwardNTT().execute(a_blk, twiddles, p, smem);
    __syncthreads();
    ForwardNTT().execute(b_blk, twiddles, p, smem);
    __syncthreads();

    const nttConst<uint32_t> c(p);   // the Barrett constants for mul, once per block
    for (uint32_t g = 0; g < ForwardNTT::ntts_per_block(); g++) {
        ForwardNTT().mul(a_blk + g * NTT_N, b_blk + g * NTT_N, c);
    }
    __syncthreads();

    InverseNTT().execute(a_blk, inv_twiddles, p, smem);
}

// Host reference: cyclic product c = a * b mod (X^N - 1, p).
static void host_cyclic_mul(const uint32_t* a, const uint32_t* b, uint32_t* c, uint32_t p) {
    std::vector<uint64_t> acc(NTT_N, 0);
    for (uint32_t i = 0; i < NTT_N; i++) {
        for (uint32_t j = 0; j < NTT_N; j++) {
            const uint32_t k = (i + j) % NTT_N;
            acc[k] = (acc[k] + static_cast<uint64_t>(a[i]) * b[j]) % p;
        }
    }
    for (uint32_t k = 0; k < NTT_N; k++) c[k] = static_cast<uint32_t>(acc[k]);
}

int main([[maybe_unused]] int argc, [[maybe_unused]] char* argv[]) {
    std::cout << "================================================================\n";
    std::cout << "Batched NTT Polynomial Multiplication Example\n";
    std::cout << "================================================================\n\n";

    std::cout << "This example multiplies polynomials in Z_p[X] / (X^N - 1) with\n";
    std::cout << "c = INTT(NTT(a) * NTT(b)). BatchesPerBlock<B> packs B small NTTs\n";
    std::cout << "into one CUDA block, so a single fused kernel runs the forward\n";
    std::cout << "NTTs, the pointwise product and the inverse NTT without leaving\n";
    std::cout << "the block. All polynomials share one prime (KoalaBear).\n";
    std::cout << "\n";
    std::cout << "Configuration: N=" << NTT_N << ", BatchesPerBlock=" << NTT_B << ", KoalaBear field, cyclic\n\n";

    constexpr uint32_t N = NTT_N;
    constexpr uint32_t p = cupqc::KoalaBear;
    constexpr uint32_t g = cupqc::KoalaBear_primitive_root_8;   // primitive 2^8 = 256-th root of unity
    const uint32_t g_inv = host_modpow(g, p - 2, p);

    /*
     * A block transforms NTT::ntts_per_block() consecutive polynomials, so the buffers hold a multiple of B
     * polynomials: the batch is rounded up and the padding polynomials are zero (and not checked).
     */
    const unsigned int batch        = 20;
    constexpr uint32_t per_block    = ForwardNTT::ntts_per_block();
    const unsigned int blocks       = (batch + per_block - 1) / per_block;
    const unsigned int padded_batch = blocks * per_block;
    const size_t       values       = static_cast<size_t>(N) * padded_batch;

    std::vector<uint32_t> h_a(values, 0), h_b(values, 0);
    uint64_t state = 0x9e3779b97f4a7c15ull;    // simple LCG for reproducible inputs in [0, p)
    auto next = [&state, p]() {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>((state >> 33) % p);
    };
    for (size_t i = 0; i < static_cast<size_t>(N) * batch; i++) {
        h_a[i] = next();
        h_b[i] = next();
    }

    uint32_t *d_a = nullptr, *d_b = nullptr, *d_tw = nullptr, *d_itw = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_a), values * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_b), values * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_tw), ForwardNTT::TwiddleSize * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_itw), InverseNTT::TwiddleSize * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), values * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), values * sizeof(uint32_t), cudaMemcpyHostToDevice));

    // One twiddle table per direction, shared by every polynomial of every block.
    make_twiddles_kernel<ForwardNTT><<<twiddle_blocks<ForwardNTT>(), twiddle_threads>>>(d_tw, p, g);
    CUDA_CHECK(cudaGetLastError());
    make_twiddles_kernel<InverseNTT><<<twiddle_blocks<InverseNTT>(), twiddle_threads>>>(d_itw, p, g_inv);
    CUDA_CHECK(cudaGetLastError());

    // The work space covers all B polynomials of the block; both directions need the same here.
    constexpr size_t smem = ForwardNTT::shared_memory_size() > InverseNTT::shared_memory_size() ? ForwardNTT::shared_memory_size()
                                                                                                 : InverseNTT::shared_memory_size();
    if (smem > 48 * 1024) CUDA_CHECK(cudaFuncSetAttribute(poly_mul_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
    poly_mul_kernel<<<blocks, ForwardNTT::block_dim, smem>>>(d_a, d_b, d_tw, d_itw, p);
    CUDA_CHECK(cudaGetLastError());

    // Errors raised while the kernels ran are reported here, before the result is used.
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint32_t> h_c(values);
    CUDA_CHECK(cudaMemcpy(h_c.data(), d_a, values * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_tw));
    CUDA_CHECK(cudaFree(d_itw));

    unsigned int errors = 0;
    std::vector<uint32_t> want(N);
    for (unsigned int poly = 0; poly < batch; poly++) {
        host_cyclic_mul(&h_a[poly * N], &h_b[poly * N], want.data(), p);
        for (uint32_t i = 0; i < N; i++) {
            if (h_c[poly * N + i] != want[i]) errors++;
        }
    }

    std::cout << "N = " << N << ", BatchesPerBlock = " << per_block << ", block_dim = " << ForwardNTT::block_dim.x
              << " (" << ForwardNTT::block_dim.x / per_block << " threads per polynomial), " << blocks << " blocks" << std::endl;
    if (errors == 0) {
        std::cout << "Cyclic products OK: " << batch << " polynomial pair(s) of degree " << N << " verified." << std::endl;
        return 0;
    }
    std::cout << "Cyclic products FAILED: " << errors << " coefficient(s) did not match." << std::endl;
    return 1;
}
