import math
import random
import unittest

from twincore_lab.core import (
    CostParams, MoE, common_prefix, distinct_cold_experts, divergence_step,
    dot_blocked, dot_exact, dot_lanes, dot_products, dot_seq, dot_splitk,
    dot_tree, expected_reuse, flip_probability, greedy_trajectory,
    implied_flip_rate, kappa, kernel_diff_stats, make_terms, rnd, silu,
    silu_lut_approx, step_time_ms, survival, tokens_per_second, ulp,
)


class TestRounding(unittest.TestCase):
    def test_bf16_grid(self):
        self.assertEqual(rnd(1.0, 7), 1.0)
        self.assertEqual(rnd(1.00390625, 7), 1.0)          # half ulp -> even
        self.assertEqual(rnd(1.01171875, 7), 1.015625)     # 1.5 ulp -> even up
        self.assertEqual(rnd(-1.01171875, 7), -1.015625)

    def test_fp32_identity_for_representable(self):
        self.assertEqual(rnd(0.1, 23), 0.10000000149011612)

    def test_zero_and_sign(self):
        self.assertEqual(rnd(0.0, 7), 0.0)
        self.assertEqual(rnd(-0.0, 7), 0.0)

    def test_ulp(self):
        self.assertEqual(ulp(1.0, 7), 2.0 ** -7)
        self.assertEqual(ulp(8.0, 23), 2.0 ** -20)

    def test_rounding_is_idempotent_and_monotone(self):
        rng = random.Random(3)
        xs = sorted(rng.gauss(0, 5) for _ in range(500))
        ys = [rnd(x, 7) for x in xs]
        self.assertEqual(ys, sorted(ys))
        self.assertTrue(all(rnd(y, 7) == y for y in ys))


class TestKernels(unittest.TestCase):
    def test_exact_oracle(self):
        self.assertEqual(dot_exact([1e16, 1.0, -1e16]), 1.0)

    def test_order_matters(self):
        # Classic cancellation: sequential loses the 1.0, tree keeps it.
        terms = [1e8, 1.0, -1e8, 1.0]
        self.assertNotEqual(dot_seq(terms, 23), dot_tree(terms, 23))

    def test_bit_exact_kernel_matches_itself(self):
        rng = random.Random(5)
        for _ in range(50):
            t = make_terms(rng, 64)
            self.assertEqual(dot_lanes(t, 7, 8, "tree"),
                             dot_lanes(list(t), 7, 8, "tree"))

    def test_lanes_with_one_lane_is_sequential(self):
        rng = random.Random(5)
        t = make_terms(rng, 37)
        self.assertEqual(dot_lanes(t, 10, 1, "seq"), dot_seq(t, 10))

    def test_splitk_one_is_sequential(self):
        rng = random.Random(5)
        t = make_terms(rng, 37)
        self.assertEqual(dot_splitk(t, 10, 1), dot_seq(t, 10))

    def test_blocked_large_block_is_sequential(self):
        rng = random.Random(5)
        t = make_terms(rng, 37)
        self.assertEqual(dot_blocked(t, 10, 128), dot_seq(t, 10))

    def test_kernels_usually_differ_at_bf16(self):
        rng = random.Random(5)
        stats = kernel_diff_stats(rng, 256, 7, trials=60)
        self.assertGreater(stats["frac_bit_diff"], 0.8)
        self.assertGreater(stats["median"], 0.0)

    def test_fp32_diff_far_smaller_than_bf16(self):
        a = kernel_diff_stats(random.Random(5), 256, 23, trials=60)
        b = kernel_diff_stats(random.Random(5), 256, 7, trials=60)
        self.assertLess(a["median"] * 1000, b["median"])

    def test_fma_differs_from_mul_add(self):
        rng = random.Random(5)
        diffs = 0
        for _ in range(100):
            xs = [rng.gauss(0, 1) for _ in range(64)]
            ws = [rng.gauss(0, 1) for _ in range(64)]
            if dot_products(xs, ws, 7, "seq", fma=True) != \
                    dot_products(xs, ws, 7, "seq", fma=False):
                diffs += 1
        self.assertGreater(diffs, 50)

    def test_kappa_grows_with_cancellation(self):
        rng = random.Random(5)
        lo = [kappa(make_terms(rng, 256, 0.95)) for _ in range(20)]
        hi = [kappa(make_terms(rng, 256, 0.5)) for _ in range(20)]
        self.assertLess(sum(lo) / len(lo), sum(hi) / len(hi))


class TestFlipsAndReuse(unittest.TestCase):
    def test_flip_probability_increases_as_precision_drops(self):
        q23 = flip_probability(random.Random(7), 256, 23, trials=120)
        q7 = flip_probability(random.Random(7), 256, 7, trials=120)
        self.assertLess(q23, q7)
        self.assertGreater(q7, 0.01)

    def test_survival_and_reuse_formulas(self):
        self.assertAlmostEqual(survival(0.01, 100), 0.99 ** 100)
        self.assertEqual(expected_reuse(0.0, 512), 512.0)
        self.assertAlmostEqual(expected_reuse(0.01, 512),
                               sum(0.99 ** i for i in range(512)), places=9)

    def test_implied_flip_rate_inverts_reuse(self):
        for q in (0.001, 0.01, 0.05):
            reuse = expected_reuse(q, 512)
            self.assertAlmostEqual(implied_flip_rate(reuse, 512), q, places=6)

    def test_common_prefix_and_divergence(self):
        self.assertEqual(common_prefix([1, 2, 3], [1, 2, 4]), 2)
        self.assertEqual(divergence_step([1, 2, 3], [1, 2, 4]), 2)
        self.assertIsNone(divergence_step([1, 2], [1, 2]))


class TestTrajectory(unittest.TestCase):
    def _pair(self, m, cold_kernel, cold_frac=1.0, gate_tol=None, seed=1000):
        rng = random.Random(seed)
        moe = MoE.random(rng)
        h0 = [rng.gauss(0, 1) for _ in range(moe.d)]
        ref, _, _ = greedy_trajectory(moe, h0, 48, m, "tree", cold_frac)
        hyb, rec, _ = greedy_trajectory(moe, h0, 48, m, cold_kernel,
                                        cold_frac, gate_tol=gate_tol)
        return ref, hyb, rec

    def test_bit_exact_kernel_never_diverges(self):
        for seed in range(1000, 1006):
            ref, hyb, _ = self._pair(7, "tree", seed=seed)
            self.assertEqual(ref, hyb)

    def test_no_cold_experts_never_diverges(self):
        ref, hyb, _ = self._pair(7, "seq", cold_frac=0.0)
        self.assertEqual(ref, hyb)

    def test_margin_gate_with_huge_tol_recovers_everything(self):
        ref, hyb, rec = self._pair(7, "seq", gate_tol=1e9)
        self.assertEqual(ref, hyb)
        self.assertEqual(rec, 48)

    def test_coupled_sampling_exact_kernel_identical(self):
        rng = random.Random(1000)
        moe = MoE.random(rng)
        h0 = [rng.gauss(0, 1) for _ in range(moe.d)]
        a, _, _ = greedy_trajectory(moe, h0, 32, 7, "tree", 1.0,
                                    rng=random.Random(42), temperature=0.7)
        b, _, _ = greedy_trajectory(moe, h0, 32, 7, "tree", 1.0,
                                    rng=random.Random(42), temperature=0.7)
        self.assertEqual(a, b)


class TestActivation(unittest.TestCase):
    def test_silu_approx_close_but_not_exact(self):
        errs = [abs(silu(x / 10) - silu_lut_approx(x / 10))
                for x in range(-50, 51)]
        self.assertLess(max(errs), 0.01)
        self.assertGreater(max(errs), 1e-4)


class TestCostModel(unittest.TestCase):
    def test_distinct_experts_bounded_and_growing(self):
        small = distinct_cold_experts(CostParams(batch=1))
        big = distinct_cold_experts(CostParams(batch=256))
        self.assertLess(small, big)
        self.assertLessEqual(big, 64 * 0.75)

    def test_twincore_between_hybrid_and_staging_at_batch16(self):
        p = CostParams(batch=16)
        self.assertLess(step_time_ms(p, "hybrid"), step_time_ms(p, "twincore"))
        self.assertLess(step_time_ms(p, "twincore"), step_time_ms(p, "staging"))
        self.assertLess(step_time_ms(p, "oracle"), step_time_ms(p, "hybrid"))

    def test_staging_amortises_with_batch(self):
        r1 = tokens_per_second(CostParams(batch=1), "twincore") / \
            tokens_per_second(CostParams(batch=1), "staging")
        r64 = tokens_per_second(CostParams(batch=64), "twincore") / \
            tokens_per_second(CostParams(batch=64), "staging")
        self.assertGreater(r1, r64)

    def test_exact_overhead_costs_throughput(self):
        a = tokens_per_second(CostParams(exact_overhead=1.0), "twincore")
        b = tokens_per_second(CostParams(exact_overhead=1.5), "twincore")
        self.assertGreater(a, b)
        self.assertAlmostEqual(
            a, tokens_per_second(CostParams(), "hybrid"), places=9)


if __name__ == "__main__":
    unittest.main()
