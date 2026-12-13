"""Pemeriksa kendala (PRD §5) dan backend PPA (PRD §6).

Pemeriksa kendala Python adalah satu-satunya penentu validitas untuk semua backend.
Backend ``analytical_v2`` adalah model analitik (BUKAN Timeloop); semua
koefisiennya berasal dari YAML dan merupakan asumsi model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from .design_space import LOOP_ORDERS, DesignConfig

ERROR_TAGS = ("L1_RF_OVERFLOW", "L2_SRAM_OVERFLOW", "PE_ARRAY_EXCEEDED",
              "AREA_BUDGET_EXCEEDED", "FACTOR_DIVISIBILITY_ERROR")
# "analytical" masih dipakai runner.py; dicatat sebagai analytical_v2.
BACKEND_ALIASES = {"analytical": "analytical_v2", "analytical_v2": "analytical_v2",
                   "timeloop": "timeloop"}
BYTES_PER_KB = 1024
PJ_PER_UJ = 1e6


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


def l1_footprint(tm1: Any, tn1: Any, tk1: Any,
                 precision: Mapping[str, int]) -> dict[str, Any]:
    """Byte per tensor dalam satu tile L1. Menerima skalar atau array NumPy."""
    return {"A": tm1 * tk1 * precision["inputs"],
            "B": tk1 * tn1 * precision["weights"],
            "C": tm1 * tn1 * precision["outputs"]}


def area_components(px: Any, py: Any, l1_bytes: Any, l2_kb: Any,
                    model: Mapping[str, float]) -> dict[str, Any]:
    """Luas (mm2) per komponen, sudah termasuk overhead."""
    pe = px * py
    k = model["area_overhead"]
    return {"PE": pe * model["pe_area_mm2"] * k,
            "L1_RF": pe * (l1_bytes / BYTES_PER_KB) * model["l1_area_mm2_per_kb_per_pe"] * k,
            "L2_SRAM": l2_kb * model["l2_area_mm2_per_kb"] * k}


def analytical_v2(dims: tuple[int, int, int], tile1: tuple[Any, Any, Any],
                  tile2: tuple[Any, Any, Any], loop_order: str, px: Any, py: Any,
                  l1_bytes: Any, l2_kb: Any, precision: Mapping[str, int],
                  model: Mapping[str, float]) -> dict[str, Any]:
    """Model PRD §6.2. ``tile1``/``tile2`` boleh skalar atau array NumPy.

    Satu-satunya implementasi rumus: dipakai evaluator dan pencarian referensi.
    """
    M, N, K = dims
    tm1, tn1, tk1 = tile1
    tm2, tn2, tk2 = tile2
    tm, tn, tk = tm1 * tm2, tn1 * tn2, tk1 * tk2
    a, b, c = precision["inputs"], precision["weights"], precision["outputs"]

    n = {"M": M // tm, "N": N // tn, "K": K // tk}          # tile DRAM
    ux, uy = np.minimum(px, tm2), np.minimum(py, tn2)        # spasial
    sc = {"M": -(-tm2 // ux), "N": -(-tn2 // uy), "K": tk2}  # tile SRAM

    def reload_factor(count: Mapping[str, Any], irrelevant: str) -> Any:
        inner = loop_order[loop_order.index(irrelevant) + 1:]
        replaced: Any = False
        for dim in inner:
            replaced = np.logical_or(replaced, count[dim] > 1)
        return np.where(replaced, count[irrelevant], 1)

    fa_n, fb_n, fc_n = (reload_factor(n, r) for r in ("N", "M", "K"))
    fa_c, fb_c, fc_c = (reload_factor(sc, r) for r in ("N", "M", "K"))

    dram = (M * K * a * fa_n + K * N * b * fb_n + M * N * c * (2 * fc_n - 1))
    tiles_dram = n["M"] * n["N"] * n["K"]
    sram = tiles_dram * (tm * tk * a * fa_c + tk * tn * b * fb_c
                         + tm * tn * c * (2 * fc_c - 1))
    macs = M * N * K
    energy_pj = (
        model["dram_energy_pj_per_byte"] * dram
        + model["sram_energy_pj_per_byte"]
        * np.sqrt(l2_kb / model["sram_energy_ref_kb"]) * sram
        + model["rf_energy_coeff"] * np.sqrt(l1_bytes / model["rf_energy_ref_bytes"])
        * model["rf_accesses_per_mac"] * macs
        + model["mac_energy_pj"] * macs)
    compute = tiles_dram * sc["M"] * sc["N"] * sc["K"] * tm1 * tn1 * tk1
    latency = np.maximum(np.maximum(compute, sram / model["sram_bandwidth_bytes_per_cycle"]),
                         dram / model["dram_bandwidth_bytes_per_cycle"])
    energy_uj = energy_pj / PJ_PER_UJ
    return {"dram_bytes": dram, "sram_bytes": sram, "macs": macs,
            "compute_cycles": compute, "energy_uJ": energy_uj,
            "latency_cycles": latency, "edp": energy_uj * latency}


class TimeloopEvaluator:
    """Penentu validitas tunggal plus perhitungan PPA untuk kandidat valid."""

    def __init__(self, architecture_path: str | Path, workload: dict[str, Any],
                 backend: str = "analytical_v2",
                 timeloop_command: str = "timeloop-model") -> None:
        if backend not in BACKEND_ALIASES:
            raise ValueError(f"Backend tidak dikenal: {backend}")
        with open(architecture_path, "r", encoding="utf-8") as stream:
            self.arch = yaml.safe_load(stream)["architecture"]
        self.workload = workload
        self.backend = BACKEND_ALIASES[backend]
        self.timeloop_command = timeloop_command
        self.M, self.N, self.K = (int(workload[k]) for k in ("M", "N", "K"))
        self.precision = self.arch["precision_bytes"]
        self.area_model = self.arch["area_model"]
        self.model = self.arch["analytical_v2"]
        self.pe_limit = int(self.arch["pe_limit"])
        self.area_budget = float(self.arch["area_budget_mm2"])

    @staticmethod
    def _diagnostic(code: str, level: str, tensor: str | None, required: float,
                    capacity: float, unit: str, breakdown: dict[str, Any],
                    excess_ratio: float | None = None) -> dict[str, Any]:
        return {"code": code, "level": level, "tensor": tensor, "required": required,
                "capacity": capacity, "unit": unit,
                "excess_ratio": required / capacity - 1.0 if excess_ratio is None else excess_ratio,
                "breakdown": breakdown}

    def check_constraints(self, c: DesignConfig) -> tuple[list[dict[str, Any]], float]:
        """Kembalikan (diagnostics, area_mm2). Daftar kosong berarti valid."""
        found: list[dict[str, Any]] = []

        l1 = l1_footprint(c.TM1, c.TN1, c.TK1, self.precision)
        if sum(l1.values()) > c.B_L1_bytes:
            found.append(self._diagnostic(
                "L1_RF_OVERFLOW", "L1_RF", max(l1, key=l1.__getitem__), sum(l1.values()),
                c.B_L1_bytes, "B", l1))

        l2 = l1_footprint(c.TM1 * c.TM2, c.TN1 * c.TN2, c.TK1 * c.TK2, self.precision)
        if sum(l2.values()) > c.B_L2_kb * BYTES_PER_KB:
            l2_kb = {name: value / BYTES_PER_KB for name, value in l2.items()}
            found.append(self._diagnostic(
                "L2_SRAM_OVERFLOW", "L2_SRAM", max(l2, key=l2.__getitem__),
                sum(l2.values()) / BYTES_PER_KB, c.B_L2_kb, "KB", l2_kb))

        if c.PX * c.PY > self.pe_limit:
            found.append(self._diagnostic(
                "PE_ARRAY_EXCEEDED", "PE_ARRAY", None, c.PX * c.PY, self.pe_limit,
                "PE", {}))

        parts = area_components(c.PX, c.PY, c.B_L1_bytes, c.B_L2_kb, self.area_model)
        area = sum(parts.values())
        if area > self.area_budget:
            found.append(self._diagnostic(
                "AREA_BUDGET_EXCEEDED", "CHIP", None, area, self.area_budget, "mm2", parts))

        for dim, size, t1, t2 in (("M", self.M, c.TM1, c.TM2), ("N", self.N, c.TN1, c.TN2),
                                  ("K", self.K, c.TK1, c.TK2)):
            if size % (t1 * t2) != 0:
                found.append(self._diagnostic(
                    "FACTOR_DIVISIBILITY_ERROR", f"TILING_{dim}", None, t1 * t2, size,
                    "elements", {"T1": t1, "T2": t2},
                    excess_ratio=float(self.arch["divisibility_excess_ratio"])))
        return found, area

    def analytical_metrics(self, c: DesignConfig) -> dict[str, float]:
        """Rincian analytical_v2 untuk satu kandidat (tanpa memeriksa kendala)."""
        raw = analytical_v2(
            (self.M, self.N, self.K), (c.TM1, c.TN1, c.TK1), (c.TM2, c.TN2, c.TK2),
            c.loop_order, c.PX, c.PY, c.B_L1_bytes, c.B_L2_kb, self.precision, self.model)
        return {name: float(value) for name, value in raw.items()}

    def evaluate(self, config: DesignConfig) -> EvalResult:
        numbers = (config.TM1, config.TN1, config.TK1, config.TM2, config.TN2, config.TK2,
                   config.PX, config.PY, config.B_L1_bytes, config.B_L2_kb)
        if config.loop_order not in LOOP_ORDERS or any(v <= 0 for v in numbers):
            raise ValueError(f"Konfigurasi di luar domain: {config}")
        diagnostics, area = self.check_constraints(config)
        if diagnostics:
            reason = "|".join(dict.fromkeys(d["code"] for d in diagnostics))
            severity = sum(d["excess_ratio"] for d in diagnostics)
            return EvalResult(False, reason, None, None, area, None, severity,
                              diagnostics, self.backend)
        if self.backend == "timeloop":
            raise RuntimeError("Backend timeloop belum diimplementasikan "
                               "(gerbang PRD §6.1 belum diputuskan)")
        metrics = self.analytical_metrics(config)
        energy, latency = metrics["energy_uJ"], metrics["latency_cycles"]
        if not all(math.isfinite(v) and v > 0 for v in (energy, latency, area)):
            raise ArithmeticError("Model analitik menghasilkan metrik non-finite/non-positive")
        return EvalResult(True, "", energy, latency, area, metrics["edp"], 0.0,
                          [], self.backend)
