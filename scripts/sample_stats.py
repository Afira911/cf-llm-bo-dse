"""Statistik sampel acak per workload (PROMPT T3): rasio valid, kode, batas latensi."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.design_space import DesignSpace  # noqa: E402
from src.timeloop_wrapper import ERROR_TAGS, TimeloopEvaluator  # noqa: E402


def sample_stats(workload: dict, samples: int, seed: int) -> dict:
    space = DesignSpace(workload["M"], workload["N"], workload["K"])
    evaluator = TimeloopEvaluator(ROOT / "configs/arch_systolic_array.yaml", workload)
    rng = np.random.default_rng(seed)
    codes: Counter[str] = Counter()
    bounds: Counter[str] = Counter()
    valid = 0
    for _ in range(samples):
        config = space.sample(rng)
        result = evaluator.evaluate(config)
        codes.update({d["code"] for d in result.diagnostics})
        if not result.valid:
            continue
        valid += 1
        metrics = evaluator.analytical_metrics(config)
        limits = {
            "compute": metrics["compute_cycles"],
            "SRAM": metrics["sram_bytes"] / evaluator.model["sram_bandwidth_bytes_per_cycle"],
            "DRAM": metrics["dram_bytes"] / evaluator.model["dram_bandwidth_bytes_per_cycle"],
        }
        bounds[max(limits, key=limits.__getitem__)] += 1
    return {
        "samples": samples, "seed": seed, "valid": valid,
        "valid_ratio_pct": 100.0 * valid / samples,
        "code_frequency_pct": {tag: 100.0 * codes[tag] / samples for tag in ERROR_TAGS},
        "latency_bound_pct_of_valid": {
            name: 100.0 * bounds[name] / valid if valid else None
            for name in ("compute", "SRAM", "DRAM")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = {}
    for path in sorted((ROOT / "configs").glob("workload_*.yaml")):
        workload = yaml.safe_load(path.read_text(encoding="utf-8"))["workload"]
        report[workload["id"]] = sample_stats(workload, args.samples, args.seed)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
