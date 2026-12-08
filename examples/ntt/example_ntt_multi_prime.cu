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
 * Several small NTTs per CUDA block, each polynomial with ITS OWN prime.
 *
 * With BatchesPerBlock<B>, B > 1, execute has an overload that takes a prime and a twiddle table per polynomial:
 *
 *   NTT().execute(data, twiddles, consts, smem);
 *
 * Polynomial g of the block (data + g * Size, g < B) uses the prime consts[g].p and the twiddle table
 * twiddles + g * TwiddleSize. The tables are laid out like the data, one after the other, so a kernel passes the
 * block's first polynomial, first constants and first table. This is the layout of an RNS representation: a
 * polynomial with big coefficients is stored as L "limbs", limb l holding the coefficients mod a prime p_l.
 *
 * This example multiplies RNS polynomials in Z_q[X] / (X^N + 1), q = p_0 p_1 ... p_{L-1} (the negacyclic product of
 * lattice cryptography), limb by limb with
 *   c_l = INTT_l( NTT_l(a_l) * NTT_l(b_l) )
 * and checks every limb against a schoolbook product on the host.
 */
constexpr uint32_t NTT_N = 1024;
constexpr uint32_t NTT_B = 4;      // limbs per block
constexpr uint32_t LIMBS = 8;      // a multiple of NTT_B: every block is full

using ForwardNTT = decltype(Algorithm<algorithm::NTT>()
                            + Direction<nttDirection::FORWARD>()
                            + TransformType<nttTransformType::NEGACYCLIC>()
                            + Precision<uint32_t>()
                            + Size<NTT_N>()
                            + BatchesPerBlock<NTT_B>()
                            + Block());

using InverseNTT = decltype(Algorithm<algorithm::NTT>()
                            + Direction<nttDirection::INVERSE>()
                            + TransformType<nttTransformType::NEGACYCLIC>()
                            + Precision<uint32_t>()
                            + Size<NTT_N>()
                            + BatchesPerBlock<NTT_B>()
                            + Block());

static_assert(LIMBS % NTT_B == 0, "the per polynomial primes fill whole blocks");
static_assert(ForwardNTT::block_dim.x == InverseNTT::block_dim.x, "both directions use the same block size here");

// ---- Host helpers: NTT friendly primes and roots of unity ----

static uint64_t host_modpow(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t result = 1;
    base %= mod;
    while (exp > 0) {
        if (exp & 1) result = result * base % mod;
        base = base * base % mod;
        exp >>= 1;
    }
    return result;
}

// Miller-Rabin, deterministic for n < 3,215,031,751 with the bases 2, 3, 5, 7.
static bool is_prime(uint32_t n) {
    if (n < 2) return false;
    for (uint32_t q : {2u, 3u, 5u, 7u}) {
        if (n % q == 0) return n == q;
    }
    uint32_t d = n - 1, s = 0;
    while ((d & 1) == 0) { d >>= 1; s++; }
    for (uint32_t a : {2u, 3u, 5u, 7u}) {
        uint64_t x = host_modpow(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (uint32_t r = 1; r < s && composite; r++) {
            x = x * x % n;
            if (x == n - 1) composite = false;
        }
        if (composite) return false;
    }
    return true;
}

// The `count` largest primes p < 2^31 with p = 1 mod `order` (order a power of two): Z_p then has the order-th roots of
// unity the NTT needs.
static std::vector<uint32_t> ntt_primes(uint32_t order, uint32_t count) {
    std::vector<uint32_t> primes;
    for (uint64_t k = ((1ull << 31) - 2) / order; k > 0 && primes.size() < count; k--) {
        const uint64_t p = k * order + 1;
        if (is_prime(static_cast<uint32_t>(p))) primes.push_back(static_cast<uint32_t>(p));
    }
    return primes;
}

// A primitive order-th root of unity mod p (order a power of two dividing p - 1): w = x^((p-1)/order) with
// w^(order/2) = -1.
static uint32_t root_of_unity(uint32_t p, uint32_t order) {
    for (uint32_t x = 2;; x++) {
        const uint64_t w = host_modpow(x, (p - 1) / order, p);
        if (host_modpow(w, order / 2, p) == p - 1) return static_cast<uint32_t>(w);
    }
}

// ---- Kernels ----

/*
 * Twiddle tables of all limbs in one launch: blockIdx.y selects the limb, whose table starts at
 * twiddles + limb * TwiddleSize. make_twiddles is grid wide over the x dimension only, so the blocks of one
 * row (blockIdx.y) share that limb's table.
 */
template<class NTT>
__global__ void make_twiddles_kernel(uint32_t* twiddles, const uint32_t* primes, const uint32_t* roots) {
    const uint32_t limb = blockIdx.y;
    NTT().make_twiddles(twiddles + static_cast<size_t>(limb) * NTT::TwiddleSize, primes[limb], roots[limb]);
}

constexpr unsigned twiddle_threads     = 256;
constexpr unsigned twiddles_per_thread = 16;
template<class NTT>
constexpr unsigned twiddle_blocks() {
    return (NTT::TwiddleSize + twiddle_threads * twiddles_per_thread - 1) / (twiddle_threads * twiddles_per_thread);
}

/*
 * Fused kernel: c_l = INTT_l(NTT_l(a_l) * NTT_l(b_l)) for the B limbs of this block.
 * The block's first limb is first = blockIdx.x * B: its data, its nttConst and its twiddle table are passed to
 * execute, which finds the other B - 1 limbs at the strides Size, 1 and TwiddleSize.
 */
__global__ void __launch_bounds__(ForwardNTT::block_dim.x) rns_poly_mul_kernel(uint32_t* a, uint32_t* b,
                                                                                const uint32_t* twiddles, const uint32_t* inv_twiddles,
                                                                                const nttConst<uint32_t>* consts) {
    extern __shared__ uint32_t smem[];
    const size_t first = static_cast<size_t>(blockIdx.x) * ForwardNTT::ntts_per_block();
    uint32_t* a_blk                   = a + first * NTT_N;
    uint32_t* b_blk                   = b + first * NTT_N;
    const uint32_t* tw_blk            = twiddles + first * ForwardNTT::TwiddleSize;
    const uint32_t* itw_blk           = inv_twiddles + first * InverseNTT::TwiddleSize;
    const nttConst<uint32_t>* c_blk   = consts + first;

    ForwardNTT().execute(a_blk, tw_blk, c_blk, smem);
    __syncthreads();
    ForwardNTT().execute(b_blk, tw_blk, c_blk, smem);
    __syncthreads();

    // Pointwise product of each limb with its own prime (nttConst carries the Barrett constants).
    for (uint32_t g = 0; g < ForwardNTT::ntts_per_block(); g++) {
        ForwardNTT().mul(a_blk + g * NTT_N, b_blk + g * NTT_N, c_blk[g]);
    }
    __syncthreads();

    InverseNTT().execute(a_blk, itw_blk, c_blk, smem);
}

// Host reference: negacyclic product c = a * b mod (X^N + 1, p).
static void host_negacyclic_mul(const uint32_t* a, const uint32_t* b, uint32_t* c, uint32_t p) {
    std::vector<uint64_t> acc(NTT_N, 0);
    for (uint32_t i = 0; i < NTT_N; i++) {
        for (uint32_t j = 0; j < NTT_N; j++) {
            const uint64_t prod = static_cast<uint64_t>(a[i]) * b[j] % p;
            if (i + j < NTT_N) acc[i + j] = (acc[i + j] + prod) % p;
            else               acc[i + j - NTT_N] = (acc[i + j - NTT_N] + p - prod) % p;   // X^N = -1
        }
    }
    for (uint32_t k = 0; k < NTT_N; k++) c[k] = static_cast<uint32_t>(acc[k]);
}

int main([[maybe_unused]] int argc, [[maybe_unused]] char* argv[]) {
    std::cout << "================================================================\n";
    std::cout << "Multi-Prime (RNS) Negacyclic NTT Example\n";
    std::cout << "================================================================\n\n";

    std::cout << "This example multiplies RNS polynomials in Z_q[X] / (X^N + 1),\n";
    std::cout << "q = p_0 p_1 ... p_{L-1}, the negacyclic ring of lattice cryptography.\n";
    std::cout << "With BatchesPerBlock<B>, execute takes a prime and a twiddle table\n";
    std::cout << "per polynomial, so each block transforms B limbs, each with its\n";
    std::cout << "own prime, in one fused kernel.\n";
    std::cout << "\n";
    std::cout << "Configuration: N=" << NTT_N << ", " << LIMBS << " limbs, BatchesPerBlock=" << NTT_B << ", negacyclic\n\n";

    constexpr uint32_t N = NTT_N;

    /*
     * The negacyclic NTT of size N needs a primitive 2N-th root of unity psi (make_twiddles takes psi forward,
     * psi^-1 inverse), so every prime is 1 mod 2N.
     */
    const std::vector<uint32_t> primes = ntt_primes(2 * N, LIMBS);
    std::vector<uint32_t> psi(LIMBS), psi_inv(LIMBS);
    std::vector<nttConst<uint32_t>> consts;
    for (uint32_t l = 0; l < LIMBS; l++) {
        psi[l]     = root_of_unity(primes[l], 2 * N);
        psi_inv[l] = static_cast<uint32_t>(host_modpow(psi[l], primes[l] - 2, primes[l]));
        consts.emplace_back(primes[l]);   // Montgomery and Barrett constants of p_l
    }

    // Random limbs, limb l in [0, p_l).
    const size_t values = static_cast<size_t>(N) * LIMBS;
    std::vector<uint32_t> h_a(values), h_b(values);
    uint64_t state = 0x9e3779b97f4a7c15ull;
    auto next = [&state]() {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(state >> 32);
    };
    for (uint32_t l = 0; l < LIMBS; l++) {
        for (uint32_t i = 0; i < N; i++) {
            h_a[l * N + i] = next() % primes[l];
            h_b[l * N + i] = next() % primes[l];
        }
    }

    uint32_t *d_a = nullptr, *d_b = nullptr, *d_tw = nullptr, *d_itw = nullptr, *d_primes = nullptr, *d_psi = nullptr, *d_psi_inv = nullptr;
    nttConst<uint32_t>* d_consts = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_a), values * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_b), values * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_tw), static_cast<size_t>(LIMBS) * ForwardNTT::TwiddleSize * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_itw), static_cast<size_t>(LIMBS) * InverseNTT::TwiddleSize * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_primes), LIMBS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_psi), LIMBS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_psi_inv), LIMBS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_consts), LIMBS * sizeof(nttConst<uint32_t>)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), values * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), values * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_primes, primes.data(), LIMBS * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_psi, psi.data(), LIMBS * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_psi_inv, psi_inv.data(), LIMBS * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_consts, consts.data(), LIMBS * sizeof(nttConst<uint32_t>), cudaMemcpyHostToDevice));

    // One table per limb and direction, contiguous (TwiddleSize apart), in two launches.
    make_twiddles_kernel<ForwardNTT><<<dim3(twiddle_blocks<ForwardNTT>(), LIMBS), twiddle_threads>>>(d_tw, d_primes, d_psi);
    CUDA_CHECK(cudaGetLastError());
    make_twiddles_kernel<InverseNTT><<<dim3(twiddle_blocks<InverseNTT>(), LIMBS), twiddle_threads>>>(d_itw, d_primes, d_psi_inv);
    CUDA_CHECK(cudaGetLastError());

    constexpr size_t smem = ForwardNTT::shared_memory_size() > InverseNTT::shared_memory_size() ? ForwardNTT::shared_memory_size()
                                                                                                 : InverseNTT::shared_memory_size();
    if (smem > 48 * 1024) CUDA_CHECK(cudaFuncSetAttribute(rns_poly_mul_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
    const unsigned int blocks = LIMBS / ForwardNTT::ntts_per_block();
    rns_poly_mul_kernel<<<blocks, ForwardNTT::block_dim, smem>>>(d_a, d_b, d_tw, d_itw, d_consts);
    CUDA_CHECK(cudaGetLastError());

    // Errors raised while the kernels ran are reported here, before the result is used.
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint32_t> h_c(values);
    CUDA_CHECK(cudaMemcpy(h_c.data(), d_a, values * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_tw));
    CUDA_CHECK(cudaFree(d_itw));
    CUDA_CHECK(cudaFree(d_primes));
    CUDA_CHECK(cudaFree(d_psi));
    CUDA_CHECK(cudaFree(d_psi_inv));
    CUDA_CHECK(cudaFree(d_consts));

    unsigned int errors = 0;
    std::vector<uint32_t> want(N);
    for (uint32_t l = 0; l < LIMBS; l++) {
        host_negacyclic_mul(&h_a[l * N], &h_b[l * N], want.data(), primes[l]);
        for (uint32_t i = 0; i < N; i++) {
            if (h_c[l * N + i] != want[i]) errors++;
        }
    }

    std::cout << "N = " << N << ", " << LIMBS << " limbs (primes " << primes.front() << " .. " << primes.back()
              << "), BatchesPerBlock = " << ForwardNTT::ntts_per_block() << ", block_dim = " << ForwardNTT::block_dim.x
              << ", " << blocks << " blocks" << std::endl;
    if (errors == 0) {
        std::cout << "Negacyclic RNS products OK: " << LIMBS << " limb(s) of degree " << N << " verified." << std::endl;
        return 0;
    }
    std::cout << "Negacyclic RNS products FAILED: " << errors << " coefficient(s) did not match." << std::endl;
    return 1;
}
