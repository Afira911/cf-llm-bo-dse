"""Optimum referensi analytical_v2 lewat pencarian MENYELURUH (PROMPT T6).

Tidak ada sampling. Pemangkasan hanya membuang titik yang melanggar kendala
(PRD §5), sehingga hasilnya optimum eksak untuk model analytical_v2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.design_space import LOOP_ORDERS, DesignConfig, DesignSpace, divisors  # noqa: E402
from src.timeloop_wrapper import (BYTES_PER_KB, TimeloopEvaluator,  # noqa: E402
                                  analytical_v2, area_components, l1_footprint)

ARCH = ROOT / "configs/arch_systolic_array.yaml"


def _tilings(dims: tuple[int, int, int]) -> np.ndarray:
    """Semua (TM1,TN1,TK1,TM2,TN2,TK2) yang memenuhi aturan pembagi."""
    pairs = [np.array([(a, b) for a in divisors(d) for b in divisors(d // a)], dtype=np.int64)
             for d in dims]
    grid = np.meshgrid(*[np.arange(len(p)) for p in pairs], indexing="ij")
    m, n, k = (p[g.ravel()] for p, g in zip(pairs, grid))
    return np.stack([m[:, 0], n[:, 0], k[:, 0], m[:, 1], n[:, 1], k[:, 1]])


def search_optimum(evaluator: TimeloopEvaluator, space: DesignSpace) -> dict:
    dims = (space.M, space.N, space.K)
    t = _tilings(dims)
    l1_need = sum(l1_footprint(t[0], t[1], t[2], evaluator.precision).values())
    l2_need = sum(l1_footprint(t[0] * t[3], t[1] * t[4], t[2] * t[5],
                               evaluator.precision).values())
    best_edp, best_config, valid_points = np.inf, None, 0
    total = (t.shape[1] * len(LOOP_ORDERS) * len(space.pe_meshes)
             * len(space.l1_capacities) * len(space.l2_capacities))
    for l1 in space.l1_capacities:
        for l2 in space.l2_capacities:
            fits = t[:, (l1_need <= l1) & (l2_need <= l2 * BYTES_PER_KB)]
            if fits.shape[1] == 0:
                continue
            for px, py in space.pe_meshes:
                area = sum(area_components(px, py, l1, l2, evaluator.area_model).values())
                if px * py > evaluator.pe_limit or area > evaluator.area_budget:
                    continue
                for order in LOOP_ORDERS:
                    edp = analytical_v2(dims, fits[:3], fits[3:], order, px, py, l1, l2,
                                        evaluator.precision, evaluator.model)["edp"]
                    valid_points += edp.size
                    index = int(np.argmin(edp))
                    if edp[index] < best_edp:
                        best_edp = float(edp[index])
                        tiles = [int(v) for v in fits[:, index]]
                        best_config = DesignConfig(*tiles, order, px, py, l1, l2)
    if best_config is None:
        raise RuntimeError("Tidak ada titik valid di ruang desain")
    check = evaluator.evaluate(best_config)
    if not check.valid or not np.isclose(check.edp, best_edp, rtol=1e-12, atol=0.0):
        raise RuntimeError(f"Verifikasi evaluator utama gagal: {check}")
    return {"edp": check.edp, "energy_uJ": check.energy_uJ,
            "latency_cycles": check.latency_cycles, "area_mm2": check.area_mm2,
            "config": best_config.to_dict(), "total_points": total,
            "valid_points": valid_points}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/reference_optimum.json")
    args = parser.parse_args()
    report = {"backend": "analytical_v2", "method": "exhaustive",
              "arch_sha256": hashlib.sha256(ARCH.read_bytes()).hexdigest(), "workloads": {}}
    for path in sorted((ROOT / "configs").glob("workload_*.yaml")):
        workload = yaml.safe_load(path.read_text(encoding="utf-8"))["workload"]
        evaluator = TimeloopEvaluator(ARCH, workload)
        space = DesignSpace(workload["M"], workload["N"], workload["K"])
        report["workloads"][workload["id"]] = search_optimum(evaluator, space)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
