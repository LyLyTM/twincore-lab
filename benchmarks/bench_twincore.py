"""Benchmarks for twincore-lab.  Run: python3 benchmarks/bench_twincore.py

Every table is a toy-model measurement (pure Python, explicit mantissa
rounding), not a reproduction of the paper's hardware numbers.  Paper
figures are only used in table 10, where the model is inverted to ask
what per-step flip rate they would imply.
"""

import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from twincore_lab.core import (  # noqa: E402
    CostParams, MoE, common_prefix, distinct_cold_experts, divergence_step,
    dot_products, expected_reuse, flip_probability, greedy_trajectory,
    implied_flip_rate, kernel_diff_stats, silu, silu_lut_approx,
    tokens_per_second,
)


def table(title):
    print(f"\n## {title}")


def t1_precision():
    table("1. Kernel deviation (tree vs seq) by accumulation precision, d=1024")
    print("mantissa_bits  median_diff  p90_diff  frac_bit_diff  median_kappa")
    for m in (23, 16, 10, 7, 5, 3):
        s = kernel_diff_stats(random.Random(11), 1024, m, trials=160)
        print(f"{m:>13}  {s['median']:.3e}  {s['p90']:.3e}  "
              f"{s['frac_bit_diff']:.2f}           {s['median_kappa']:.1f}")


def t2_dimension():
    table("2. Deviation by dot dimension d (logit units, 1/sqrt(d) scaling)")
    print("d      m=23        m=10        m=7         kappa")
    for d in (64, 256, 1024, 4096, 16384):
        row = []
        kap = None
        for m in (23, 10, 7):
            s = kernel_diff_stats(random.Random(12), d, m, trials=120)
            row.append(s["median"])
            kap = s["median_kappa"]
        print(f"{d:<6} {row[0]:.3e}  {row[1]:.3e}  {row[2]:.3e}  {kap:.1f}")


def t3_cancellation():
    # Terms are rescaled so the exact sum is O(sqrt(d)) at every sign
    # bias; otherwise a biased sign inflates the result itself and the
    # absolute deviation grows for a trivial reason.  What cancellation
    # (kappa) should drive is deviation at fixed result magnitude.
    table("3. Cancellation (kappa) at fixed result magnitude, d=1024, m=7")
    print("sign_bias  kappa   median_abs_diff  median_signed_diff  flip_prob")
    from twincore_lab.core import dot_seq, dot_tree, kappa, make_terms
    import math
    for p in (0.99, 0.9, 0.75, 0.6, 0.5):
        rng = random.Random(13)
        diffs, kaps, flips, signed = [], [], 0, []
        for _ in range(260):
            dev = 0.0
            for j in range(2):
                t = make_terms(rng, 1024, p)
                exact = math.fsum(t)
                scale = math.sqrt(1024) / max(abs(exact), 1e-9)
                t = [v * scale for v in t]
                kaps.append(kappa(t))
                d = (dot_seq(t, 7) - dot_tree(t, 7)) / math.sqrt(1024)
                diffs.append(abs(d)); signed.append(d)
                dev += d if j == 0 else -d
            if dev > rng.expovariate(1.0 / 0.35):
                flips += 1
        diffs.sort(); kaps.sort()
        signed.sort()
        print(f"{p:<9}  {kaps[len(kaps)//2]:<6.1f}  "
              f"{diffs[len(diffs)//2]:.3e}        "
              f"{signed[len(signed)//2]:+.3e}          {flips/260:.3f}")


def t4_almost_exact():
    table("4. 'Almost exact' kernels vs GPU tree, d=1024, m=7 (median diff, frac bit-diff)")
    for name in ("seq", "lanes8", "lanes8_seqcombine", "blocked32",
                 "splitk4", "splitk16"):
        s = kernel_diff_stats(random.Random(15), 1024, 7, trials=140,
                              kernel_a="tree", kernel_b=name)
        print(f"{name:<20} {s['median']:.3e}  {s['frac_bit_diff']:.2f}")


def t5_fma_activation():
    table("5. FMA vs mul-then-add, and SiLU approximation error")
    rng = random.Random(16)
    for m in (23, 10, 7):
        diffs, frac = [], 0
        for _ in range(160):
            xs = [rng.gauss(0, 1) for _ in range(256)]
            ws = [rng.gauss(0, 1) for _ in range(256)]
            a = dot_products(xs, ws, m, "seq", fma=True)
            b = dot_products(xs, ws, m, "seq", fma=False)
            diffs.append(abs(a - b) / 16)
            frac += (a != b)
        print(f"m={m:<3} FMA-vs-muladd median {statistics.median(diffs):.3e} "
              f"frac_bit_diff {frac/160:.2f}")
    errs = [abs(silu(x / 20) - silu_lut_approx(x / 20))
            for x in range(-120, 121)]
    print(f"SiLU LUT-approx max err {max(errs):.2e}  rms "
          f"{(sum(e*e for e in errs)/len(errs))**0.5:.2e}")


def t6_flip_vs_gap():
    table("6. Argmax flip probability by top-2 margin scale, d=1024")
    print("gap_mean   m=23      m=10      m=7       m=5")
    for gap in (0.05, 0.15, 0.35, 0.8, 2.0):
        row = [flip_probability(random.Random(17), 1024, m, gap_scale=gap,
                                trials=260) for m in (23, 10, 7, 5)]
        print(f"{gap:<9}  " + "  ".join(f"{q:.4f}" for q in row))


def _traj_pair(seed, m, cold, gate_tol=None, steps=48, layers=2,
               temperature=0.0):
    rng = random.Random(seed)
    moe = MoE.random(rng, layers=layers)
    h0 = [rng.gauss(0, 1) for _ in range(moe.d)]
    kw = dict(rng=random.Random(999), temperature=temperature) \
        if temperature else {}
    ref, _, margins = greedy_trajectory(moe, h0, steps, m, "tree", cold, **kw)
    kw2 = dict(rng=random.Random(999), temperature=temperature) \
        if temperature else {}
    hyb, rec, _ = greedy_trajectory(moe, h0, steps, m, "seq", cold,
                                    gate_tol=gate_tol, **kw2)
    return ref, hyb, rec, margins


def t7_trajectory():
    table("7. Stateful MoE: greedy divergence and prefix reuse (48 steps, 12 seeds)")
    print("m    cold  diverged  mean_reuse/48  median_margin")
    for m in (23, 10, 7, 5):
        for cold in (0.5, 1.0):
            div = reuse = 0
            margins = []
            for seed in range(1000, 1012):
                ref, hyb, _, mg = _traj_pair(seed, m, cold)
                div += divergence_step(ref, hyb) is not None
                reuse += common_prefix(ref, hyb)
                margins += mg
            print(f"{m:<4} {cold:<5} {div}/12      {reuse/12:.1f}          "
                  f"{statistics.median(margins):.3f}")


def t8_margin_gate():
    table("8. Margin gate (m=7, cold=1.0, 16 seeds): recover step on GPU if gap < tol")
    print("tol     recovery_rate  diverged  mean_reuse/48")
    refs = {}
    for tol in (0.0, 0.01, 0.03, 0.1, 0.3, 1.0):
        div = reuse = rec = 0
        for seed in range(1000, 1016):
            if seed not in refs:
                refs[seed] = _traj_pair(seed, 7, 1.0)[0]
            _, hyb, r, _ = _traj_pair(seed, 7, 1.0,
                                      gate_tol=tol if tol > 0 else None)
            div += divergence_step(refs[seed], hyb) is not None
            reuse += common_prefix(refs[seed], hyb)
            rec += r
        print(f"{tol:<7} {rec/(16*48):.3f}          {div}/16      {reuse/16:.1f}")


def t9_layers_sampling():
    table("9. Divergence vs depth (layers) and vs sampling temperature, m=7, cold=1.0")
    for layers in (1, 2, 4):
        div = reuse = 0
        for seed in range(1000, 1012):
            ref, hyb, _, _ = _traj_pair(seed, 7, 1.0, layers=layers)
            div += divergence_step(ref, hyb) is not None
            reuse += common_prefix(ref, hyb)
        print(f"layers={layers}  diverged {div}/12  mean_reuse {reuse/12:.1f}/48")
    for temp in (0.0, 0.3, 0.7, 1.2):
        div = reuse = 0
        for seed in range(1000, 1012):
            ref, hyb, _, _ = _traj_pair(seed, 7, 1.0, temperature=temp)
            div += divergence_step(ref, hyb) is not None
            reuse += common_prefix(ref, hyb)
        print(f"temp={temp}   diverged {div}/12  mean_reuse {reuse/12:.1f}/48 "
              f"(coupled RNG)")


def t10_paper_inversion():
    table("10. Paper reuse 114 -> 272 tok/req: implied per-step flip rate q")
    print("history_len  q(reuse=114)  q(reuse=272)  survival_272steps_at_q114")
    for length in (256, 384, 512, 1024, 2048):
        q1 = implied_flip_rate(114, length)
        q2 = implied_flip_rate(272, length)
        print(f"{length:<12} {q1:.4f}        {q2:.4f}        "
              f"{(1-q1)**272:.3f}")
    print("expected reuse at L=512 by q:")
    for q in (0.0, 0.001, 0.003, 0.01, 0.03, 0.1):
        print(f"  q={q:<6} reuse {expected_reuse(q, 512):.0f}")


def t11_cost_batch():
    table("11. Cost model tok/s by batch (staging exact / hybrid inexact / twincore exact)")
    print("batch  staging  hybrid  twincore  oracle  twin/staging  twin/hybrid")
    for b in (1, 2, 4, 8, 16, 32, 64):
        p = CostParams(batch=b)
        st, hy, tw, orc = (tokens_per_second(p, mode) for mode in
                           ("staging", "hybrid", "twincore", "oracle"))
        print(f"{b:<6} {st:<8.0f} {hy:<7.0f} {tw:<9.0f} {orc:<7.0f} "
              f"{tw/st:.2f}x         {tw/hy:.3f}")


def t12_cost_sweeps():
    table("12. Cost crossovers at batch=16: expert size, PCIe, cold fraction, exact overhead")
    for mb in (4, 12, 24, 48, 96):
        p = CostParams(batch=16, expert_mb=mb)
        print(f"expert_mb={mb:<4} staging {tokens_per_second(p,'staging'):.0f} "
              f"twincore {tokens_per_second(p,'twincore'):.0f} "
              f"ratio {tokens_per_second(p,'twincore')/tokens_per_second(p,'staging'):.2f}x")
    for bw in (8, 16, 32, 64, 128):
        p = CostParams(batch=16, pcie_gbps=bw)
        print(f"pcie={bw:<4}GB/s staging {tokens_per_second(p,'staging'):.0f} "
              f"ratio {tokens_per_second(p,'twincore')/tokens_per_second(p,'staging'):.2f}x")
    for cf in (0.25, 0.5, 0.75, 1.0):
        p = CostParams(batch=16, cold_frac=cf)
        print(f"cold_frac={cf:<5} staging {tokens_per_second(p,'staging'):.0f} "
              f"hybrid {tokens_per_second(p,'hybrid'):.0f} "
              f"twincore {tokens_per_second(p,'twincore'):.0f}")
    for ov in (1.0, 1.12, 1.3, 1.6, 2.0):
        p = CostParams(batch=16, exact_overhead=ov)
        print(f"exact_overhead={ov:<5} twincore {tokens_per_second(p,'twincore'):.0f} "
              f"retention_vs_hybrid "
              f"{tokens_per_second(p,'twincore')/tokens_per_second(p,'hybrid'):.3f}")


def t13_distinct():
    table("13. Distinct cold experts per step (staging transfer driver)")
    print("batch  locality=0  locality=0.6  locality=0.9   (pool=48 cold experts)")
    for b in (1, 4, 16, 64, 256):
        row = [distinct_cold_experts(CostParams(batch=b, locality=loc))
               for loc in (0.0, 0.6, 0.9)]
        print(f"{b:<6} {row[0]:.1f}        {row[1]:.1f}          {row[2]:.1f}")


def t14_batch_invariance():
    table("14. Batch invariance: same request, different split-k (all-GPU), d=1024, m=7")
    for name in ("splitk4", "splitk16", "blocked32"):
        s = kernel_diff_stats(random.Random(18), 1024, 7, trials=140,
                              kernel_a="seq", kernel_b=name)
        q = flip_probability(random.Random(19), 1024, 7, trials=260,
                             kernel_a="seq", kernel_b=name)
        print(f"seq vs {name:<10} median_diff {s['median']:.3e}  "
              f"frac_bit_diff {s['frac_bit_diff']:.2f}  flip_prob {q:.3f}")


def t15_eligibility():
    table("15. Eligibility gate: fraction of steps fully exact vs expert support")
    print("support_frac  eligible_step_rate(k_cold~1.5)  eligible_batch16_step")
    for s in (0.5, 0.7, 0.85, 0.95, 1.0):
        per_req = s ** 1.5
        per_batch = s ** (16 * 1.5)
        print(f"{s:<13} {per_req:.3f}                            {per_batch:.4f}")


if __name__ == "__main__":
    start = time.time()
    for fn in (t1_precision, t2_dimension, t3_cancellation, t4_almost_exact,
               t5_fma_activation, t6_flip_vs_gap, t7_trajectory,
               t8_margin_gate, t9_layers_sampling, t10_paper_inversion,
               t11_cost_batch, t12_cost_sweeps, t13_distinct,
               t14_batch_invariance, t15_eligibility):
        fn()
    print(f"\nTotal benchmark time: {time.time() - start:.0f}s")
