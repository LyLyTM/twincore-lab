"""Toy simulation of bit-exact heterogeneous CPU-GPU MoE serving.

Mechanism under study (TwinCore, arXiv:2612.28716): cold MoE experts are
offloaded to the CPU to save VRAM, but a standard CPU kernel sums products
in a different order than a GPU Tensor Core kernel.  Floating-point
addition is not associative, so pre-sampling logits differ in the last
bits; when the top-2 logit margin is smaller than that difference, greedy
decoding flips token, the trajectory diverges from the GPU reference, and
cached GPU prefixes stop matching.  TwinCore maps output channels onto
AVX2 lanes to mirror the GPU arithmetic bit-for-bit, with an eligibility
gate and in-place GPU recovery under the VRAM cap.

This module models, in pure Python with explicit mantissa rounding:

* reduction kernels (sequential, tree, strided lanes, split-k, FMA vs
  mul-then-add) and their deviation from the exact sum;
* argmax flips as a function of margin, dimension, cancellation and
  accumulation precision;
* a stateful toy MoE whose greedy trajectory can diverge through cold
  experts computed with a mismatched kernel;
* prefix-cache reuse lost to divergence, and the per-step flip rate the
  paper's reuse numbers would imply under this model;
* a margin gate (recover the step on GPU when the top-2 gap is small)
  versus an oracle gate and an eligibility gate;
* a serving cost model: GPU staging (exact, PCIe-bound) vs naive hybrid
  (fast, inexact) vs bit-exact hybrid (slightly slower CPU kernel).
"""

from __future__ import annotations

import math
import random
import struct
from dataclasses import dataclass


# --------------------------------------------------------------------------
# Floating-point rounding to m mantissa bits (round-half-even on the
# mantissa grid; exponent range is left unbounded, which is fine for the
# magnitudes used here).
# --------------------------------------------------------------------------

_pack_d = struct.Struct(">d").pack
_unpack_q = struct.Struct(">Q").unpack
_pack_q = struct.Struct(">Q").pack
_unpack_d = struct.Struct(">d").unpack


def rnd(x: float, m: int) -> float:
    """Round x to a float with m stored mantissa bits, round-half-even
    (m=23 ~ fp32, 10 ~ fp16, 7 ~ bf16, 3 ~ fp8-e4m3-ish).  Implemented by
    masking the float64 bit pattern; the exponent range stays float64's,
    which does not matter at the magnitudes used here."""
    if x == 0.0 or not math.isfinite(x) or m >= 52:
        return x
    bits = _unpack_q(_pack_d(x))[0]
    drop = 52 - m
    mask = (1 << drop) - 1
    rem = bits & mask
    half = 1 << (drop - 1)
    bits &= ~mask
    if rem > half or (rem == half and (bits >> drop) & 1):
        bits += 1 << drop
    return _unpack_d(_pack_q(bits))[0]


def ulp(x: float, m: int) -> float:
    if x == 0.0:
        return 2.0 ** (-m)
    _, exp = math.frexp(abs(x))
    return 2.0 ** (exp - 1 - m)


# --------------------------------------------------------------------------
# Reduction kernels.  Each takes the list of product terms and the
# accumulation mantissa width, and rounds after every addition, the way
# real hardware does.
# --------------------------------------------------------------------------

def dot_seq(terms, m: int) -> float:
    """CPU-style sequential accumulation."""
    s = 0.0
    for v in terms:
        s = rnd(s + v, m)
    return s


def dot_tree(terms, m: int) -> float:
    """GPU-style pairwise tree reduction."""
    t = list(terms)
    if not t:
        return 0.0
    while len(t) > 1:
        nxt = [rnd(t[i] + t[i + 1], m) for i in range(0, len(t) - 1, 2)]
        if len(t) % 2:
            nxt.append(t[-1])
        t = nxt
    return t[0]


def dot_lanes(terms, m: int, lanes: int = 8, combine: str = "tree") -> float:
    """Strided partial sums (AVX2-lane style): lane j accumulates terms
    j, j+lanes, j+2*lanes, ... sequentially, then lanes are combined.

    TwinCore's trick is to choose the lane mapping so this equals the GPU
    tree bit-for-bit; here we can also study 'almost exact' variants where
    the lanes match but the horizontal combine order does not."""
    partials = []
    for j in range(lanes):
        s = 0.0
        for i in range(j, len(terms), lanes):
            s = rnd(s + terms[i], m)
        partials.append(s)
    if combine == "tree":
        return dot_tree(partials, m)
    if combine == "seq":
        return dot_seq(partials, m)
    raise ValueError(combine)


def dot_blocked(terms, m: int, block: int = 32) -> float:
    """Sequential inside blocks of `block`, tree across block partials
    (a common tiled-kernel shape)."""
    partials = [dot_seq(terms[i:i + block], m)
                for i in range(0, len(terms), block)]
    return dot_tree(partials, m)


def dot_splitk(terms, m: int, splits: int) -> float:
    """Split-k: `splits` contiguous chunks summed sequentially, partials
    combined by tree.  Real kernels pick splits from batch/shape, so the
    same request can reduce differently under different batchmates."""
    if splits <= 1:
        return dot_seq(terms, m)
    n = len(terms)
    bounds = [round(i * n / splits) for i in range(splits + 1)]
    partials = [dot_seq(terms[bounds[i]:bounds[i + 1]], m)
                for i in range(splits)]
    return dot_tree(partials, m)


def dot_exact(terms) -> float:
    """Correctly rounded exact sum (oracle)."""
    return math.fsum(terms)


def dot_products(xs, ws, m: int, order: str = "seq", fma: bool = False) -> float:
    """Dot product of xs and ws.  With fma=False each product is rounded
    to m bits before accumulation; with fma=True the exact product enters
    the addition and only the sum is rounded (products of two m-bit
    mantissas are exact in float64 for m <= 26)."""
    if fma:
        terms = [x * w for x, w in zip(xs, ws)]
    else:
        terms = [rnd(x * w, m) for x, w in zip(xs, ws)]
    if order == "seq":
        return dot_seq(terms, m)
    if order == "tree":
        return dot_tree(terms, m)
    raise ValueError(order)


KERNELS = {
    "seq": dot_seq,
    "tree": dot_tree,
    "lanes8": lambda t, m: dot_lanes(t, m, 8, "tree"),
    "lanes8_seqcombine": lambda t, m: dot_lanes(t, m, 8, "seq"),
    "blocked32": lambda t, m: dot_blocked(t, m, 32),
    "splitk4": lambda t, m: dot_splitk(t, m, 4),
    "splitk16": lambda t, m: dot_splitk(t, m, 16),
}


# --------------------------------------------------------------------------
# Term generation with controlled cancellation.
# kappa = sum|t_i| / |sum t_i| is the condition number of the sum: how
# much larger the partial sums are than the answer.  Sign bias p moves
# kappa from ~sqrt(d) (p=0.5, random walk) down towards 1 (p -> 1).
# --------------------------------------------------------------------------

def make_terms(rng: random.Random, d: int, sign_bias: float = 0.5,
               sigma: float = 1.0):
    terms = []
    for _ in range(d):
        mag = abs(rng.gauss(0.0, sigma))
        terms.append(mag if rng.random() < sign_bias else -mag)
    return terms


def kappa(terms) -> float:
    denom = abs(math.fsum(terms))
    return sum(abs(v) for v in terms) / max(denom, 1e-300)


def kernel_diff_stats(rng, d, m, sign_bias=0.5, trials=200,
                      kernel_a="tree", kernel_b="seq"):
    """Distribution of |kernel_a - kernel_b| over random term vectors,
    normalised by 1/sqrt(d) so it reads in logit units when terms come
    from a d-dimensional dot with 1/sqrt(d) scaling."""
    ka, kb = KERNELS[kernel_a], KERNELS[kernel_b]
    diffs, kaps, frac = [], [], 0
    for _ in range(trials):
        t = make_terms(rng, d, sign_bias)
        a, b = ka(t, m), kb(t, m)
        diffs.append(abs(a - b) / math.sqrt(d))
        kaps.append(kappa(t))
        frac += (a != b)
    diffs.sort()
    kaps.sort()
    n = len(diffs)
    return {
        "median": diffs[n // 2],
        "p90": diffs[int(0.9 * n)],
        "mean": sum(diffs) / n,
        "frac_bit_diff": frac / n,
        "median_kappa": kaps[n // 2],
    }


# --------------------------------------------------------------------------
# Argmax flips.  Two competing logits differ by `gap`; each logit is a
# dot product computed by a different kernel on the two machines, so the
# perturbation of the gap is the difference of two kernel deviations.
# --------------------------------------------------------------------------

def flip_probability(rng, d, m, gap_scale=0.35, sign_bias=0.5, trials=400,
                     kernel_a="tree", kernel_b="seq"):
    """P(argmax flips) when the top-2 gap is Exp(mean=gap_scale) — a
    reasonable stand-in for the top-2 spacing of many roughly Gaussian
    logits — and each logit carries an independent kernel deviation."""
    ka, kb = KERNELS[kernel_a], KERNELS[kernel_b]
    flips = 0
    for _ in range(trials):
        gap = rng.expovariate(1.0 / gap_scale)
        dev = 0.0
        for _ in range(2):                      # perturbation of each logit
            t = make_terms(rng, d, sign_bias)
            dev += (kb(t, m) - ka(t, m)) / math.sqrt(d) * (1 if _ == 0 else -1)
        if dev > gap:
            flips += 1
    return flips / trials


def survival(q: float, steps: int) -> float:
    """P(no flip in `steps` greedy steps) at per-step flip rate q."""
    return (1.0 - q) ** steps


def expected_reuse(q: float, length: int) -> float:
    """Expected common-prefix length (tokens) between a cached reference
    history of `length` tokens and a regenerated one whose per-step flip
    rate is q: sum_{i=0}^{L-1} (1-q)^i."""
    if q <= 0:
        return float(length)
    return (1.0 - (1.0 - q) ** length) / q


def implied_flip_rate(reuse: float, length: int) -> float:
    """Invert expected_reuse: the per-step flip rate that would produce
    the observed mean prefix reuse for histories of `length` tokens."""
    if reuse >= length:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if expected_reuse(mid, length) > reuse:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------
# Stateful toy MoE.  Hidden state h (dim d) passes through L layers; each
# layer routes to top-k experts (linear maps with a SiLU), hot experts run
# the GPU tree kernel, cold experts run whichever kernel the serving mode
# dictates.  Logits come from an unembedding; greedy token feeds back
# into h, so a single flip makes the trajectories unrelated afterwards.
# --------------------------------------------------------------------------

def silu(x: float) -> float:
    if x < -30:
        return 0.0
    return x / (1.0 + math.exp(-x))


_SIGMOID_LUT = [1.0 / (1.0 + math.exp(-(-8.0 + 0.25 * i))) for i in range(65)]


def silu_lut_approx(x: float) -> float:
    """SiLU via a 0.25-step sigmoid lookup table with linear interpolation
    (the kind of fused-activation shortcut that breaks bit-exactness even
    when the reduction order matches)."""
    if x <= -8.0:
        return x * _SIGMOID_LUT[0]
    if x >= 8.0:
        return x * _SIGMOID_LUT[-1]
    pos = (x + 8.0) / 0.25
    i = int(pos)
    frac = pos - i
    sig = _SIGMOID_LUT[i] * (1.0 - frac) + _SIGMOID_LUT[i + 1] * frac
    return x * sig


@dataclass
class MoE:
    d: int = 16
    vocab: int = 32
    experts: int = 8
    layers: int = 2
    topk: int = 2
    # weights[layer][expert] = matrix rows; router[layer][expert] = vector
    weights: list = None
    router: list = None
    unembed: list = None
    embed: list = None

    @classmethod
    def random(cls, rng: random.Random, **kw) -> "MoE":
        moe = cls(**kw)
        d, E, L, V = moe.d, moe.experts, moe.layers, moe.vocab
        scale = 1.0 / math.sqrt(d)
        moe.weights = [
            [[[rng.gauss(0, scale) for _ in range(d)] for _ in range(d)]
             for _ in range(E)]
            for _ in range(L)]
        moe.router = [
            [[rng.gauss(0, scale) for _ in range(d)] for _ in range(E)]
            for _ in range(L)]
        moe.unembed = [[rng.gauss(0, scale) for _ in range(d)]
                       for _ in range(V)]
        moe.embed = [[rng.gauss(0, 0.6) for _ in range(d)] for _ in range(V)]
        return moe


def _matvec(rows, x, m: int, kernel: str):
    out = []
    for row in rows:
        terms = [rnd(a * b, m) for a, b in zip(row, x)]
        out.append(KERNELS[kernel](terms, m) if kernel in KERNELS
                   else dot_tree(terms, m))
    return out


def moe_logits(moe: MoE, h, m: int, cold_kernel: str, cold_frac: float,
               activation=silu):
    """One forward pass.  Experts with index >= (1-cold_frac)*E are cold
    and use `cold_kernel`; hot experts always use the GPU tree kernel.
    The unembedding (LM head) stays on GPU in every mode."""
    d, E = moe.d, moe.experts
    n_hot = round((1.0 - cold_frac) * E)
    x = list(h)
    for layer in range(moe.layers):
        scores = [math.fsum(r * v for r, v in zip(moe.router[layer][e], x))
                  for e in range(E)]
        chosen = sorted(range(E), key=lambda e: -scores[e])[:moe.topk]
        delta = [0.0] * d
        for e in chosen:
            kernel = "tree" if e < n_hot else cold_kernel
            y = _matvec(moe.weights[layer][e], x, m, kernel)
            gate = 1.0 / moe.topk
            for i in range(d):
                delta[i] += gate * activation(y[i])
        x = [0.92 * x[i] + delta[i] for i in range(d)]
    logits = []
    for row in moe.unembed:
        terms = [rnd(a * b, m) for a, b in zip(row, x)]
        logits.append(dot_tree(terms, m))
    return logits


def greedy_trajectory(moe: MoE, h0, steps: int, m: int, cold_kernel: str,
                      cold_frac: float, gate_tol: float | None = None,
                      rng: random.Random | None = None,
                      temperature: float = 0.0):
    """Greedy (or coupled-sampling) decode.

    gate_tol: margin gate — if the top-2 gap of the computed logits is
    below gate_tol, the step is 'recovered' by recomputing with the exact
    GPU kernel for every expert (counted in recoveries).  Returns
    (tokens, recoveries, margins)."""
    h = list(h0)
    tokens, margins = [], []
    recoveries = 0
    for _ in range(steps):
        logits = moe_logits(moe, h, m, cold_kernel, cold_frac)
        order = sorted(range(moe.vocab), key=lambda i: -logits[i])
        gap = logits[order[0]] - logits[order[1]]
        margins.append(gap)
        if gate_tol is not None and gap < gate_tol and cold_kernel != "tree":
            logits = moe_logits(moe, h, m, "tree", cold_frac)
            order = sorted(range(moe.vocab), key=lambda i: -logits[i])
            recoveries += 1
        if temperature > 0 and rng is not None:
            # Gumbel-max with the caller's RNG stream: two runs sharing
            # the stream draw identical noise (coupled sampling).
            best, best_val = order[0], -1e300
            for i in range(moe.vocab):
                u = max(rng.random(), 1e-12)
                val = logits[i] / temperature - math.log(-math.log(u))
                if val > best_val:
                    best, best_val = i, val
            tok = best
        else:
            tok = order[0]
        tokens.append(tok)
        emb = moe.embed[tok]
        h = [0.97 * h[i] + 0.55 * emb[i] for i in range(moe.d)]
    return tokens, recoveries, margins


def common_prefix(a, b) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def divergence_step(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None


# --------------------------------------------------------------------------
# Serving cost model.
#   staging : cold expert weights are copied over PCIe to the GPU when
#             needed (exact arithmetic, transfer-bound).  Distinct cold
#             experts touched per step amortise over the batch.
#   hybrid  : cold experts run on CPU with a conventional kernel (fast,
#             inexact) — CPU work scales with tokens, no transfer.
#   twincore: cold experts run on CPU with the bit-exact lane-mapped
#             kernel, `exact_overhead` times slower than the naive one.
#   oracle  : everything resident on GPU (VRAM-unconstrained bound).
# --------------------------------------------------------------------------

@dataclass
class CostParams:
    batch: int = 16
    experts: int = 64
    topk: int = 2
    cold_frac: float = 0.75        # fraction of experts offloaded
    expert_mb: float = 48.0        # weight bytes per expert (FP8-ish)
    pcie_gbps: float = 32.0        # effective PCIe bandwidth
    gpu_base_ms: float = 4.0       # fixed hot-path time per step
    gpu_per_token_ms: float = 0.18  # marginal GPU time per token in batch
    cpu_expert_ms: float = 1.6    # CPU time per cold expert per token
    cpu_parallel: int = 8          # effective CPU parallelism over tokens
    exact_overhead: float = 1.12   # bit-exact kernel vs naive CPU kernel
    locality: float = 0.6          # router locality: 0 = uniform experts


def distinct_cold_experts(p: CostParams) -> float:
    """Expected distinct cold experts touched by one decode step.
    Uniform routing: E_c * (1 - (1 - 1/E_c)^(B*k_c)).  Locality shrinks
    the effective expert pool the batch draws from."""
    e_cold = max(1.0, p.experts * p.cold_frac)
    k_cold = p.topk * p.cold_frac
    pool = e_cold ** (1.0 - p.locality) * max(1.0, k_cold) ** p.locality
    pool = min(e_cold, max(pool, k_cold))
    draws = p.batch * k_cold
    return pool * (1.0 - (1.0 - 1.0 / pool) ** draws)


def step_time_ms(p: CostParams, mode: str) -> float:
    k_cold = p.topk * p.cold_frac
    gpu = p.gpu_base_ms + p.gpu_per_token_ms * p.batch
    if mode == "oracle":
        return gpu
    if mode == "staging":
        transfer = distinct_cold_experts(p) * p.expert_mb / p.pcie_gbps
        # MB / (GB/s) = ms when MB and GB use the same 1000-based unit
        return gpu + transfer
    if mode in ("hybrid", "twincore"):
        cpu = p.batch * k_cold * p.cpu_expert_ms / p.cpu_parallel
        if mode == "twincore":
            cpu *= p.exact_overhead
        # CPU cold-expert work overlaps the GPU hot path only partially;
        # model the step as max plus a synchronisation tail.
        return max(gpu, cpu) + 0.15 * min(gpu, cpu)
    raise ValueError(mode)


def tokens_per_second(p: CostParams, mode: str) -> float:
    return p.batch * 1000.0 / step_time_ms(p, mode)
