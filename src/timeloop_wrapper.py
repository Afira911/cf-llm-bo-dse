"""Timeloop adapter and deterministic analytical fallback evaluator."""
from __future__ import annotations

import math
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .design_space import DesignConfig, factor_consistent

ERROR_TAGS = ("FACTOR_DIVISIBILITY_ERROR", "PE_ARRAY_EXCEEDED", "L1_RF_OVERFLOW",
              "L2_SRAM_OVERFLOW", "AREA_BUDGET_EXCEEDED")


@dataclass
class EvalResult:
    valid: bool
    error_reason: str
    energy_uJ: float | None
    latency_cycles: float | None
    area_mm2: float
    edp: float | None
    violation_severity: float
    diagnostics: list[dict[str, Any]] = field(default_factory=list)
    backend: str = ""


class TimeloopEvaluator:
    """Single authority for feasibility and PPA; analytical backend is always available."""
    def __init__(self, architecture_path: str | Path, workload: dict[str, Any],
                 backend: str = "analytical", timeloop_command: str = "timeloop-model") -> None:
        with open(architecture_path, "r", encoding="utf-8") as stream:
            self.arch = yaml.safe_load(stream)["architecture"]
        self.workload = workload
        self.backend = backend
        self.timeloop_command = timeloop_command
        self.M, self.N, self.K = (int(workload[k]) for k in ("M", "N", "K"))
        self.precision = self.arch["precision_bytes"]
        self.model = self.arch["analytical_model"]

    @staticmethod
    def parse_diagnostics(text: str) -> list[str]:
        found = [tag for tag in ERROR_TAGS if tag in text]
        if "register file" in text.lower() and "L1_RF_OVERFLOW" not in found:
            found.append("L1_RF_OVERFLOW")
        if "global buffer" in text.lower() and "L2_SRAM_OVERFLOW" not in found:
            found.append("L2_SRAM_OVERFLOW")
        return found

    def _footprints(self, c: DesignConfig) -> tuple[float, float]:
        p = self.precision
        l1 = (c.TM1 * c.TK1 * p["inputs"] + c.TK1 * c.TN1 * p["weights"]
              + c.TM1 * c.TN1 * p["outputs"])
        l2_bytes = (c.TM1*c.TM2*c.TK1*c.TK2*p["inputs"]
                    + c.TK1*c.TK2*c.TN1*c.TN2*p["weights"]
                    + c.TM1*c.TM2*c.TN1*c.TN2*p["outputs"])
        return float(l1), float(l2_bytes / 1024.0)

    def _area(self, c: DesignConfig) -> float:
        m = self.model
        pe_count = c.PX * c.PY
        # L1 is replicated per PE; L2 is a shared SRAM capacity.
        return (pe_count * m["pe_area_mm2"]
                + pe_count * (c.B_L1_bytes / 1024.0) * m["l1_area_mm2_per_kb_per_pe"]
                + c.B_L2_kb * m["l2_area_mm2_per_kb"]) * m["area_safety_overhead"]

    def _analytical_metrics(self, c: DesignConfig, l1: float, l2: float,
                            area: float) -> tuple[float, float]:
        m = self.model
        ops = 2.0 * self.M * self.N * self.K
        input_bytes = self.M * self.K * self.precision["inputs"]
        weight_bytes = self.K * self.N * self.precision["weights"]
        output_bytes = self.M * self.N * self.precision["outputs"]
        total_bytes = input_bytes + weight_bytes + output_bytes
        # Reuse estimates are bounded and monotonic in tile capacity.
        l1_reuse = max(1.0, min(float(self.M*self.N*self.K), l1 / 6.0))
        l2_reuse = max(1.0, min(float(self.M*self.N*self.K), l2 * 1024.0 / 6.0))
        dram_traffic = total_bytes * max(1.0, ops / (l2_reuse * 1024.0))
        sram_traffic = total_bytes * max(1.0, ops / (l1_reuse * 256.0))
        rf_traffic = total_bytes * 3.0
        energy_pj = (dram_traffic*m["dram_energy_pj_per_byte"]
                     + sram_traffic*m["sram_energy_pj_per_byte"]
                     + rf_traffic*m["rf_energy_pj_per_byte"] + ops*m["mac_energy_pj"])
        pe_count = max(1, c.PX*c.PY)
        compute_cycles = ops / (2.0 * pe_count)
        memory_cycles = (dram_traffic / max(1.0, pe_count) * m["dram_latency_cycles"] / 1024.0
                         + sram_traffic / max(1.0, pe_count) * m["sram_latency_cycles"] / 256.0
                         + rf_traffic / max(1.0, pe_count) * m["rf_latency_cycles"] / 64.0)
        latency = max(compute_cycles, memory_cycles, 1.0)
        # area is intentionally returned independently of feasibility.
        return energy_pj / 1_000_000.0, latency

    def evaluate(self, config: DesignConfig) -> EvalResult:
        reasons: list[str] = []
        if not factor_consistent(config, self.M, self.N, self.K):
            reasons.append("FACTOR_DIVISIBILITY_ERROR")
        pe_count = config.PX * config.PY
        if pe_count > int(self.arch["pe_limit"]):
            reasons.append("PE_ARRAY_EXCEEDED")
        l1, l2 = self._footprints(config)
        if l1 > config.B_L1_bytes:
            reasons.append("L1_RF_OVERFLOW")
        if l2 > config.B_L2_kb:
            reasons.append("L2_SRAM_OVERFLOW")
        area = self._area(config)
        if area > float(self.arch["area_budget_mm2"]):
            reasons.append("AREA_BUDGET_EXCEEDED")
        severity = 0.0
        if "PE_ARRAY_EXCEEDED" in reasons:
            severity += pe_count / max(1, int(self.arch["pe_limit"])) - 1.0
        if "L1_RF_OVERFLOW" in reasons:
            severity += l1 / max(1, config.B_L1_bytes) - 1.0
        if "L2_SRAM_OVERFLOW" in reasons:
            severity += l2 / max(1, config.B_L2_kb) - 1.0
        if "AREA_BUDGET_EXCEEDED" in reasons:
            severity += area / float(self.arch["area_budget_mm2"]) - 1.0
        if "FACTOR_DIVISIBILITY_ERROR" in reasons:
            severity += 1.0
        if reasons:
            return EvalResult(False, "|".join(reasons), None, None, max(area, 1e-12), None,
                              max(severity, 1e-9), backend=self.backend)
        if self.backend == "timeloop":
            return self._evaluate_timeloop(config, area)
        energy, latency = self._analytical_metrics(config, l1, l2, area)
        if not all(math.isfinite(v) and v > 0 for v in (energy, latency, area)):
            raise ArithmeticError("Model analitik menghasilkan metrik non-finite/non-positive")
        return EvalResult(True, "", energy, latency, area, energy*latency, 0.0,
                          backend=self.backend)

    def _evaluate_timeloop(self, config: DesignConfig, area: float) -> EvalResult:
        if shutil.which(self.timeloop_command) is None:
            raise RuntimeError("timeloop-model tidak ditemukan; gunakan backend='analytical'")
        # Timeloop requires a problem/architecture/mapspace input bundle. This adapter
        # deliberately fails clearly until those external deployment files are supplied.
        raise RuntimeError("Backend Timeloop terdeteksi, tetapi bundle YAML Timeloop belum dikonfigurasi. "
                           "Gunakan fallback analytical atau lengkapi adapter deployment.")
