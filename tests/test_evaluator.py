"""Tes kendala, diagnosis (PRD §5, §7) dan model analytical_v2 (PRD §6.2)."""
from pathlib import Path

import pytest
import yaml

from src.design_space import LOOP_ORDERS, DesignConfig
from src.timeloop_wrapper import TimeloopEvaluator

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT / "configs/arch_systolic_array.yaml"
RESNET = {"M": 784, "N": 128, "K": 1152, "id": "resnet50_conv2d"}
BERT = {"M": 512, "N": 3072, "K": 768, "id": "bert_matmul"}
SMALL = {"M": 64, "N": 64, "K": 8, "id": "small"}


def evaluator(workload=RESNET, **kwargs):
    return TimeloopEvaluator(ARCH, workload, **kwargs)


def cfg(tm1=1, tn1=1, tk1=1, tm2=1, tn2=1, tk2=1, order="MNK",
        px=8, py=8, l1=256, l2=32):
    return DesignConfig(tm1, tn1, tk1, tm2, tn2, tk2, order, px, py, l1, l2)


def codes(result):
    return [d["code"] for d in result.diagnostics]


# --- kendala dan diagnosis -------------------------------------------------

def test_l1_overflow_diagnostic_matches_hand_calculation():
    result = evaluator().evaluate(cfg(8, 16, 8))  # A=64, B=128, C=512 -> 704 B
    assert not result.valid
    assert result.error_reason == "L1_RF_OVERFLOW"
    assert result.diagnostics == [{
        "code": "L1_RF_OVERFLOW", "level": "L1_RF", "tensor": "C",
        "required": 704, "capacity": 256, "unit": "B", "excess_ratio": 1.75,
        "breakdown": {"A": 64, "B": 128, "C": 512}}]
    assert result.violation_severity == 1.75
    assert result.energy_uJ is None and result.latency_cycles is None and result.edp is None
    assert result.area_mm2 == pytest.approx(0.20608)


def test_l2_overflow_diagnostic_matches_hand_calculation():
    result = evaluator().evaluate(cfg(tm2=112, tn2=64, tk2=128))
    assert result.error_reason == "L2_SRAM_OVERFLOW"
    diag = result.diagnostics[0]
    assert (diag["level"], diag["tensor"], diag["unit"]) == ("L2_SRAM", "C", "KB")
    assert diag["required"] == 50.0 and diag["capacity"] == 32
    assert diag["excess_ratio"] == 0.5625
    assert diag["breakdown"] == {"A": 14.0, "B": 8.0, "C": 28.0}


def test_pe_exceeded_diagnostic():
    result = evaluator().evaluate(cfg(px=64, py=32, l1=64))
    assert result.error_reason == "PE_ARRAY_EXCEEDED"
    diag = result.diagnostics[0]
    assert (diag["tensor"], diag["required"], diag["capacity"]) == (None, 2048, 1024)
    assert diag["excess_ratio"] == 1.0


def test_area_budget_diagnostic():
    result = evaluator().evaluate(cfg(px=32, py=16, l1=2048, l2=512))
    assert result.error_reason == "AREA_BUDGET_EXCEEDED"
    diag = result.diagnostics[0]
    assert diag["tensor"] is None and diag["unit"] == "mm2"
    assert diag["required"] == pytest.approx(6.35904)
    assert diag["excess_ratio"] == pytest.approx(0.271808)
    assert sum(diag["breakdown"].values()) == pytest.approx(diag["required"])


def test_divisibility_diagnostic():
    result = evaluator().evaluate(cfg(tm1=3))  # 3 tidak membagi 784
    assert result.error_reason == "FACTOR_DIVISIBILITY_ERROR"
    diag = result.diagnostics[0]
    assert (diag["required"], diag["capacity"], diag["excess_ratio"]) == (3, 784, 1.0)
    assert diag["breakdown"] == {"T1": 3, "T2": 1}


def test_multiple_violations_are_all_reported_and_summed():
    result = evaluator().evaluate(cfg(16, 16, 16, 49, 8, 72, px=64, py=32, l1=1024))
    expected = ["L1_RF_OVERFLOW", "L2_SRAM_OVERFLOW", "PE_ARRAY_EXCEEDED",
                "AREA_BUDGET_EXCEEDED"]
    assert codes(result) == expected
    assert result.error_reason == "|".join(expected)
    assert result.violation_severity == pytest.approx(
        sum(d["excess_ratio"] for d in result.diagnostics))


def test_l1_exactly_at_capacity_is_valid():
    assert evaluator().evaluate(cfg(4, 4, 8, l1=128)).valid  # 32+32+64 = 128


def test_l2_exactly_at_capacity_is_valid():
    result = evaluator(BERT).evaluate(cfg(tm2=64, tn2=64, tk2=128))  # 32768 B
    assert result.valid


def test_pe_exactly_at_limit_is_valid():
    assert evaluator().evaluate(cfg(px=32, py=32, l1=64)).valid


def test_area_exactly_at_budget_is_valid():
    ev = evaluator()
    config = cfg(px=32, py=16, l1=1024, l2=256)
    ev.area_budget = ev.evaluate(config).area_mm2
    assert ev.evaluate(config).valid


def test_invalid_loop_order_is_rejected():
    with pytest.raises(ValueError):
        evaluator().evaluate(cfg(order="XYZ"))


# --- analytical_v2 ---------------------------------------------------------

# n=(4,4,2), c=(2,2,2); dihitung tangan dari PRD §6.2
BASE = dict(tk1=2, tm2=16, tn2=16, tk2=2, l1=512, l2=256)
EXPECTED = {  # order: (DRAM_bytes, SRAM_bytes)
    "MNK": (20480, 40960), "MKN": (51712, 104448), "NMK": (20480, 40960),
    "NKM": (51712, 104448), "KMN": (51712, 104448), "KNM": (51712, 104448),
}


@pytest.mark.parametrize("order", LOOP_ORDERS)
def test_reload_factors_per_loop_order(order):
    metrics = evaluator(SMALL).analytical_metrics(cfg(order=order, **BASE))
    assert (metrics["dram_bytes"], metrics["sram_bytes"]) == EXPECTED[order]


def test_reload_factor_skips_loops_with_count_one():
    # n_K = 1: urutan MNK tidak punya loop >1 di dalam N, jadi A dimuat sekali.
    config = cfg(tk1=4, tm2=16, tn2=16, tk2=2, order="MNK", l1=512, l2=256)
    metrics = evaluator(SMALL).analytical_metrics(config)
    assert metrics["dram_bytes"] == 512 * 1 + 512 * 4 + 16384


def test_macs_energy_latency_edp_by_hand():
    ev = evaluator(SMALL)
    config = cfg(order="MNK", **BASE)
    metrics = ev.analytical_metrics(config)
    assert metrics["macs"] == 64 * 64 * 8
    assert metrics["compute_cycles"] == 512
    result = ev.evaluate(config)
    assert result.valid and result.backend == "analytical_v2"
    assert result.energy_uJ == pytest.approx(2.0414464)
    assert result.latency_cycles == pytest.approx(1280.0)
    assert result.edp == pytest.approx(2.0414464 * 1280.0)


def test_sram_and_rf_energy_scale_with_sqrt_capacity():
    ev = evaluator(SMALL)
    big = ev.evaluate(cfg(order="MNK", **BASE)).energy_uJ
    small = ev.evaluate(cfg(order="MNK", **{**BASE, "l1": 128, "l2": 64})).energy_uJ
    # SRAM: 327680 pJ -> separuh; RF: 49152 pJ -> separuh
    assert big - small == pytest.approx((327680 + 49152) / 2 / 1e6)


def test_loop_order_changes_result():
    ev = evaluator(SMALL)
    assert ev.evaluate(cfg(order="MNK", **BASE)).edp != ev.evaluate(cfg(order="KNM", **BASE)).edp


def test_area_can_exceed_budget_inside_domain():
    result = evaluator().evaluate(cfg(px=32, py=32, l1=2048, l2=1024))
    assert result.area_mm2 > 5.0 and "AREA_BUDGET_EXCEEDED" in result.error_reason


def test_more_pes_do_not_automatically_reduce_memory_latency():
    ev = evaluator(SMALL)
    few = ev.analytical_metrics(cfg(order="MNK", **BASE))
    many = ev.analytical_metrics(cfg(order="MNK", px=16, py=16, **BASE))
    assert many["compute_cycles"] < few["compute_cycles"]
    assert many["latency_cycles"] == few["latency_cycles"] == 1280.0


# --- backend dan konfigurasi -----------------------------------------------

def test_legacy_analytical_name_maps_to_v2():
    assert evaluator(backend="analytical").backend == "analytical_v2"


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError):
        evaluator(backend="tebakan")


def test_timeloop_backend_never_silently_uses_analytical_model():
    with pytest.raises(RuntimeError):
        evaluator(backend="timeloop").evaluate(cfg())


def test_yaml_coefficients_match_prd():
    arch = yaml.safe_load(ARCH.read_text(encoding="utf-8"))["architecture"]
    assert arch["area_model"] == {
        "pe_area_mm2": 0.0008, "l1_area_mm2_per_kb_per_pe": 0.004,
        "l2_area_mm2_per_kb": 0.002, "area_overhead": 1.15}
    assert list(arch["analytical_v2"].values()) == [80, 8, 256, 0.15, 512, 10, 0.8, 128, 16]


def test_resnet_workload_matches_prd():
    path = ROOT / "configs/workload_resnet50_conv2d.yaml"
    workload = yaml.safe_load(path.read_text(encoding="utf-8"))["workload"]
    assert (workload["M"], workload["N"], workload["K"]) == (784, 128, 1152)
