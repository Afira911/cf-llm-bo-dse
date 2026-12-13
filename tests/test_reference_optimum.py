"""Pencarian referensi harus sama dengan brute force lewat evaluator utama."""
from itertools import product
from pathlib import Path

from scripts.reference_optimum import search_optimum
from src.design_space import LOOP_ORDERS, DesignConfig, DesignSpace, divisors
from src.timeloop_wrapper import TimeloopEvaluator

ROOT = Path(__file__).resolve().parents[1]
TINY = {"M": 16, "N": 12, "K": 8, "id": "tiny"}


def test_search_matches_brute_force_on_tiny_workload():
    evaluator = TimeloopEvaluator(ROOT / "configs/arch_systolic_array.yaml", TINY)
    space = DesignSpace(16, 12, 8, pe_meshes=((8, 8), (64, 32)),
                        l1_capacities=(64, 2048), l2_capacities=(32, 1024))

    def pairs(d):
        return [(a, b) for a in divisors(d) for b in divisors(d // a)]

    best, n_valid, n_total = None, 0, 0
    for (m1, m2), (n1, n2), (k1, k2), order, (px, py), l1, l2 in product(
            pairs(16), pairs(12), pairs(8), LOOP_ORDERS, space.pe_meshes,
            space.l1_capacities, space.l2_capacities):
        n_total += 1
        result = evaluator.evaluate(
            DesignConfig(m1, n1, k1, m2, n2, k2, order, px, py, l1, l2))
        if result.valid:
            n_valid += 1
            best = result.edp if best is None else min(best, result.edp)

    found = search_optimum(evaluator, space)
    assert found["edp"] == best
    assert found["total_points"] == n_total
    assert found["valid_points"] == n_valid
    assert evaluator.evaluate(DesignConfig(**found["config"])).edp == best
