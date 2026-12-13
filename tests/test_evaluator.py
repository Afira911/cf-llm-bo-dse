from pathlib import Path

from src.design_space import DesignConfig
from src.timeloop_wrapper import TimeloopEvaluator

ROOT = Path(__file__).resolve().parents[1]
WORKLOAD = {"M": 3136, "N": 128, "K": 1152, "id": "resnet50_conv2d"}


def evaluator():
    return TimeloopEvaluator(ROOT / "configs/arch_systolic_array.yaml", WORKLOAD)


def test_l1_overflow_has_explicit_diagnostic():
    cfg = DesignConfig(16, 16, 16, 1, 1, 1, "MNK", 8, 8, 64, 1024)
    result = evaluator().evaluate(cfg)
    assert not result.valid
    assert "L1_RF_OVERFLOW" in result.error_reason
    assert result.energy_uJ is None and result.edp is None
    assert result.area_mm2 > 0


def test_valid_result_has_finite_positive_metrics():
    cfg = DesignConfig(1, 1, 1, 1, 1, 1, "MNK", 8, 8, 2048, 1024)
    result = evaluator().evaluate(cfg)
    assert result.valid
    assert result.energy_uJ > 0
    assert result.latency_cycles > 0
    assert result.area_mm2 > 0
    assert result.edp == result.energy_uJ * result.latency_cycles


def test_error_parser_recognizes_tags():
    tags = evaluator().parse_diagnostics("L1_RF_OVERFLOW and L2_SRAM_OVERFLOW")
    assert tags == ["L1_RF_OVERFLOW", "L2_SRAM_OVERFLOW"]


def test_l2_overflow_and_pe_array_diagnostics():
    l2_cfg = DesignConfig(1, 1, 1, 3136, 128, 1152, "MNK", 8, 8, 64, 32)
    l2_result = evaluator().evaluate(l2_cfg)
    assert "L2_SRAM_OVERFLOW" in l2_result.error_reason

    pe_cfg = DesignConfig(1, 1, 1, 1, 1, 1, "MNK", 64, 32, 64, 32)
    pe_result = evaluator().evaluate(pe_cfg)
    assert "PE_ARRAY_EXCEEDED" in pe_result.error_reason


def test_area_budget_diagnostic_is_enforced():
    ev = evaluator()
    cfg = DesignConfig(1, 1, 1, 1, 1, 1, "MNK", 128, 64, 64, 1024)
    result = ev.evaluate(cfg)
    assert "AREA_BUDGET_EXCEEDED" in result.error_reason


def test_eval_result_contract_has_diagnostics_and_backend():
    cfg = DesignConfig(1, 1, 1, 1, 1, 1, "MNK", 8, 8, 2048, 1024)
    result = evaluator().evaluate(cfg)
    assert result.diagnostics == []
    assert result.backend
