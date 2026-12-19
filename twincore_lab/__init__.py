"""Toy simulation of bit-exact heterogeneous CPU-GPU MoE serving (arXiv:2612.28716)."""

from .core import (CostParams, MoE, common_prefix, distinct_cold_experts,
                   divergence_step, dot_exact, dot_lanes, dot_seq, dot_tree,
                   expected_reuse, flip_probability, greedy_trajectory,
                   implied_flip_rate, kernel_diff_stats, rnd,
                   tokens_per_second)

__all__ = ["CostParams", "MoE", "common_prefix", "distinct_cold_experts",
           "divergence_step", "dot_exact", "dot_lanes", "dot_seq",
           "dot_tree", "expected_reuse", "flip_probability",
           "greedy_trajectory", "implied_flip_rate", "kernel_diff_stats",
           "rnd", "tokens_per_second"]
