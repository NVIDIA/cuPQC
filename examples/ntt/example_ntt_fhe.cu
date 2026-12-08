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
#include <utility>

using namespace cupqc;

/*
 * An FHE style configuration: RNS polynomials of degree N = 2^16 in Z_q[X] / (X^N + 1), 32 bit limbs.
 *
 * Lattice based FHE schemes (CKKS, BGV, BFV) work with polynomials of large degree (2^15 .. 2^17) whose
 * coefficients are taken modulo a large q = p_0 p_1 ... p_{L-1}. In the RNS representation a polynomial is L limbs,
 * limb l holding the coefficients mod a word sized prime p_l, and every limb is transformed with its own prime and
 * its own twiddle table. The ring is negacyclic (X^N = -1): TransformType<NEGACYCLIC>.
 *
 * Here N = 2^16, 32 bit values and LIMBS = 24 primes. A 32 or 64 bit NTT of Size 8192 and up is a staged NTT: two
 * kernels, stage 1 and stage 2, around the sub-transform size M = NTT::SubSize the library picks (K = N / M):
 *
 *   forward  stage 1: M / stage_1_columns_per_block() blocks (the K-point column transforms)
 *   forward  stage 2: K / stage_2_rows_per_block()    blocks (the M-point row transforms)
 *   inverse  stage 1: K / stage_1_rows_per_block()    blocks
 *   inverse  stage 2: M / stage_2_columns_per_block() blocks
 *
 * The staged calls use blockIdx.x only, so one launch covers all limbs with a 2D grid: blockIdx.y selects the limb,
 * its data (data + limb * N), its prime and its twiddle table (twiddles + limb * TwiddleSize).
 *
 * The example multiplies a by b = c1 X^k1 + c2 X^k2 limb by limb, c = INTT(NTT(a) * NTT(b)), and checks the result
 * on the host: multiplying by a monomial is a rotation where the coefficients that wrap past X^N change sign.
 */
constexpr uint32_t NTT_N = 1u << 16;
constexpr uint32_t LIMBS = 24;

using ForwardNTT = decltype(Algorithm<algorithm::NTT>()
                            + Direction<nttDirection::FORWARD>()
                            + TransformType<nttTransformType::NEGACYCLIC>()
                            + Precision<uint32_t>()
                            + Size<NTT_N>()
                            + Block());

using InverseNTT = decltype(Algorithm<algorithm::NTT>()
                            + Direction<nttDirection::INVERSE>()
                            + TransformType<nttTransformType::NEGACYCLIC>()
                            + Precision<uint32_t>()
                            + Size<NTT_N>()
                            + Block());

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

// The `count` largest primes p < 2^31 with p = 1 mod `order` (order a power of two).
static std::vector<uint32_t> ntt_primes(uint32_t order, uint32_t count) {
    std::vector<uint32_t> primes;
    for (uint64_t k = ((1ull << 31) - 2) / order; k > 0 && primes.size() < count; k--) {
        const uint64_t p = k * order + 1;
        if (is_prime(static_cast<uint32_t>(p))) primes.push_back(static_cast<uint32_t>(p));
    }
    return primes;
}

// A primitive order-th root of unity mod p (order a power of two dividing p - 1).
static uint32_t root_of_unity(uint32_t p, uint32_t order) {
    for (uint32_t x = 2;; x++) {
        const uint64_t w = host_modpow(x, (p - 1) / order, p);
        if (host_modpow(w, order / 2, p) == p - 1) return static_cast<uint32_t>(w);
    }
}

// ---- Kernels ----

// Twiddle tables of all limbs in one launch (blockIdx.y = limb); make_twiddles is grid wide over x only.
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
 * The two stages of a staged NTT for all limbs: blockIdx.x selects the columns / rows of the stage (used by
 * stage_*_execute), blockIdx.y the limb. The data between the stages may be partially reduced: stage 2 takes it
 * as stage 1 left it. Both stages launch with NTT::block_dim threads.
 */
template<class NTT>
__global__ void __launch_bounds__(NTT::block_dim.x) stage_1_kernel(uint32_t* data, const uint32_t* twiddles, const uint32_t* primes) {
    extern __shared__ uint32_t smem[];
    const uint32_t limb = blockIdx.y;
    NTT().stage_1_execute(data + static_cast<size_t>(limb) * NTT::Size, twiddles + static_cast<size_t>(limb) * NTT::TwiddleSize,
                          primes[limb], smem);
}

template<class NTT>
__global__ void __launch_bounds__(NTT::block_dim.x) stage_2_kernel(uint32_t* data, const uint32_t* twiddles, const uint32_t* primes) {
    extern __shared__ uint32_t smem[];
    const uint32_t limb = blockIdx.y;
    NTT().stage_2_execute(data + static_cast<size_t>(limb) * NTT::Size, twiddles + static_cast<size_t>(limb) * NTT::TwiddleSize,
                          primes[limb], smem);
}

/*
 * Pointwise product of the transformed limbs, a_l[i] = a_l[i] * b_l[i] mod p_l.
 *
 * NTT::mul is a pointwise operation on Size consecutive values with all threads of one block (Barrett, with the
 * constants of an nttConst); it does not depend on the transform. It is provided for the single block Sizes, so
 * for a staged polynomial we take it from a descriptor of a single block Size (SliceNTT, never used to transform)
 * and let each block multiply one slice of SliceNTT::Size values: blockIdx.x selects the slice, blockIdx.y the limb.
 */
constexpr uint32_t SLICE = 1024;
static_assert(NTT_N % SLICE == 0, "the slices cover the polynomial");

using SliceNTT = decltype(Algorithm<algorithm::NTT>()
                          + Direction<nttDirection::FORWARD>()
                          + Precision<uint32_t>()
                          + Size<SLICE>()
                          + Block());

__global__ void __launch_bounds__(SliceNTT::block_dim.x) pointwise_mul_kernel(uint32_t* a, const uint32_t* b, const nttConst<uint32_t>* consts) {
    const uint32_t limb  = blockIdx.y;
    const size_t   slice = static_cast<size_t>(limb) * NTT_N + static_cast<size_t>(blockIdx.x) * SliceNTT::Size;
    SliceNTT().mul(a + slice, b + slice, consts[limb]);
}

// ---- Host: launch helpers ----

template<class NTT>
static void allow_shared_memory() {
    constexpr size_t s1 = NTT::stage_1_shared_memory_size();
    constexpr size_t s2 = NTT::stage_2_shared_memory_size();
    if (s1 > 48 * 1024) CUDA_CHECK(cudaFuncSetAttribute(stage_1_kernel<NTT>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(s1)));
    if (s2 > 48 * 1024) CUDA_CHECK(cudaFuncSetAttribute(stage_2_kernel<NTT>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(s2)));
}

// Forward NTT of all limbs: two launches.
static void forward_pass(uint32_t* data, const uint32_t* twiddles, const uint32_t* primes) {
    constexpr uint32_t M = ForwardNTT::SubSize, K = NTT_N / M;
    const dim3 s1_grid(M / ForwardNTT::stage_1_columns_per_block(), LIMBS);
    const dim3 s2_grid(K / ForwardNTT::stage_2_rows_per_block(), LIMBS);
    stage_1_kernel<ForwardNTT><<<s1_grid, ForwardNTT::block_dim, ForwardNTT::stage_1_shared_memory_size()>>>(data, twiddles, primes);
    CUDA_CHECK(cudaGetLastError());
    stage_2_kernel<ForwardNTT><<<s2_grid, ForwardNTT::block_dim, ForwardNTT::stage_2_shared_memory_size()>>>(data, twiddles, primes);
    CUDA_CHECK(cudaGetLastError());
}

// Inverse NTT of all limbs (scaled by N^-1 mod p_l): two launches.
static void inverse_pass(uint32_t* data, const uint32_t* twiddles, const uint32_t* primes) {
    constexpr uint32_t M = InverseNTT::SubSize, K = NTT_N / M;
    const dim3 s1_grid(K / InverseNTT::stage_1_rows_per_block(), LIMBS);
    const dim3 s2_grid(M / InverseNTT::stage_2_columns_per_block(), LIMBS);
    stage_1_kernel<InverseNTT><<<s1_grid, InverseNTT::block_dim, InverseNTT::stage_1_shared_memory_size()>>>(data, twiddles, primes);
    CUDA_CHECK(cudaGetLastError());
    stage_2_kernel<InverseNTT><<<s2_grid, InverseNTT::block_dim, InverseNTT::stage_2_shared_memory_size()>>>(data, twiddles, primes);
    CUDA_CHECK(cudaGetLastError());
}

int main([[maybe_unused]] int argc, [[maybe_unused]] char* argv[]) {
    std::cout << "================================================================\n";
    std::cout << "FHE-Style Staged Negacyclic NTT Example\n";
    std::cout << "================================================================\n\n";

    std::cout << "This example runs an FHE-style configuration (CKKS, BGV, BFV):\n";
    std::cout << "RNS polynomials of degree N = 2^16 in Z_q[X] / (X^N + 1) with\n";
    std::cout << "32-bit limbs. At this size the NTT is staged (two kernels), and\n";
    std::cout << "a 2D grid covers every limb in one launch per stage.\n";
    std::cout << "\n";
    std::cout << "Configuration: N=" << NTT_N << ", " << LIMBS << " limbs, staged, negacyclic\n\n";

    constexpr uint32_t N = NTT_N;

    // Primes p_l = 1 mod 2N: the negacyclic NTT takes a primitive 2N-th root psi (psi^-1 for the inverse).
    const std::vector<uint32_t> primes = ntt_primes(2 * N, LIMBS);
    if (primes.size() != LIMBS) {
        std::cout << "Not enough primes found." << std::endl;
        return 1;
    }
    std::vector<uint32_t> psi(LIMBS), psi_inv(LIMBS);
    std::vector<nttConst<uint32_t>> consts;
    for (uint32_t l = 0; l < LIMBS; l++) {
        psi[l]     = root_of_unity(primes[l], 2 * N);
        psi_inv[l] = static_cast<uint32_t>(host_modpow(psi[l], primes[l] - 2, primes[l]));
        consts.emplace_back(primes[l]);   // Montgomery and Barrett constants of p_l, for mul
    }

    // a: random limbs in [0, p_l). b = c1 X^k1 + c2 X^k2, the same in every limb.
    constexpr uint32_t k1 = 1, k2 = N - 3;
    constexpr uint32_t c1 = 3, c2 = 5;
    const size_t values = static_cast<size_t>(N) * LIMBS;
    std::vector<uint32_t> h_a(values), h_b(values, 0);
    uint64_t state = 0x9e3779b97f4a7c15ull;
    for (uint32_t l = 0; l < LIMBS; l++) {
        for (uint32_t i = 0; i < N; i++) {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            h_a[static_cast<size_t>(l) * N + i] = static_cast<uint32_t>(state >> 32) % primes[l];
        }
        h_b[static_cast<size_t>(l) * N + k1] = c1;
        h_b[static_cast<size_t>(l) * N + k2] = c2;
    }

    uint32_t *d_a = nullptr, *d_b = nullptr, *d_tw = nullptr, *d_itw = nullptr, *d_primes = nullptr, *d_psi = nullptr, *d_psi_inv = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_a), values * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_b), values * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_tw), static_cast<size_t>(LIMBS) * ForwardNTT::TwiddleSize * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_itw), static_cast<size_t>(LIMBS) * InverseNTT::TwiddleSize * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_primes), LIMBS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_psi), LIMBS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_psi_inv), LIMBS * sizeof(uint32_t)));
    nttConst<uint32_t>* d_consts = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_consts), LIMBS * sizeof(nttConst<uint32_t>)));
    CUDA_CHECK(cudaMemcpy(d_consts, consts.data(), LIMBS * sizeof(nttConst<uint32_t>), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), values * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), values * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_primes, primes.data(), LIMBS * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_psi, psi.data(), LIMBS * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_psi_inv, psi_inv.data(), LIMBS * sizeof(uint32_t), cudaMemcpyHostToDevice));

    // One table per limb and direction (TwiddleSize = N entries each), generated once and reused for every product.
    make_twiddles_kernel<ForwardNTT><<<dim3(twiddle_blocks<ForwardNTT>(), LIMBS), twiddle_threads>>>(d_tw, d_primes, d_psi);
    CUDA_CHECK(cudaGetLastError());
    make_twiddles_kernel<InverseNTT><<<dim3(twiddle_blocks<InverseNTT>(), LIMBS), twiddle_threads>>>(d_itw, d_primes, d_psi_inv);
    CUDA_CHECK(cudaGetLastError());

    allow_shared_memory<ForwardNTT>();
    allow_shared_memory<InverseNTT>();

    // c = INTT(NTT(a) * NTT(b)), all limbs at once: 2 + 2 + 1 + 2 launches.
    forward_pass(d_a, d_tw, d_primes);
    forward_pass(d_b, d_tw, d_primes);
    pointwise_mul_kernel<<<dim3(N / SliceNTT::Size, LIMBS), SliceNTT::block_dim>>>(d_a, d_b, d_consts);
    CUDA_CHECK(cudaGetLastError());
    inverse_pass(d_a, d_itw, d_primes);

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

    /*
     * Check: a * c X^k mod (X^N + 1) moves a_i to i + k, negated when i + k wraps past N.
     */
    unsigned int errors = 0;
    for (uint32_t l = 0; l < LIMBS; l++) {
        const uint64_t p = primes[l];
        const uint32_t* a = &h_a[static_cast<size_t>(l) * N];
        std::vector<uint64_t> want(N, 0);
        for (uint32_t i = 0; i < N; i++) {
            for (const auto& term : {std::pair<uint32_t, uint32_t>{k1, c1}, std::pair<uint32_t, uint32_t>{k2, c2}}) {
                const uint32_t j    = i + term.first;
                const uint64_t prod = static_cast<uint64_t>(a[i]) * term.second % p;
                if (j < N) want[j]     = (want[j] + prod) % p;
                else       want[j - N] = (want[j - N] + p - prod) % p;
            }
        }
        for (uint32_t i = 0; i < N; i++) {
            if (h_c[static_cast<size_t>(l) * N + i] != want[i]) errors++;
        }
    }

    std::cout << "N = " << N << " (M = " << ForwardNTT::SubSize << ", K = " << N / ForwardNTT::SubSize << "), " << LIMBS
              << " limbs (primes " << primes.front() << " .. " << primes.back() << "), block_dim = " << ForwardNTT::block_dim.x
              << std::endl;
    if (errors == 0) {
        std::cout << "Negacyclic RNS products OK: " << LIMBS << " limb(s) of degree " << N << " verified." << std::endl;
        return 0;
    }
    std::cout << "Negacyclic RNS products FAILED: " << errors << " coefficient(s) did not match." << std::endl;
    return 1;
}
