from pathlib import Path

from src.design_space import DesignSpace
from src.llm_agent import ConstraintFeedbackLLMAgent
from src.optimizers import (CSV_COLUMNS, CFLLMBOOptimizer, LLMOnlyOptimizer,
                            RandomSearchOptimizer, VanillaGPBOOptimizer)
from src.timeloop_wrapper import TimeloopEvaluator

ROOT = Path(__file__).resolve().parents[1]


def setup_components():
    workload = {"M": 3136, "N": 128, "K": 1152, "id": "resnet50_conv2d"}
    space = DesignSpace(3136, 128, 1152)
    evaluator = TimeloopEvaluator(ROOT / "configs/arch_systolic_array.yaml", workload)
    agent = ConstraintFeedbackLLMAgent(space)
    return space, evaluator, agent


def test_all_methods_preserve_exact_evaluation_budget_and_schema():
    space, evaluator, agent = setup_components()
    common = (space, evaluator, "resnet50_conv2d", 42, 10)
    optimizers = [RandomSearchOptimizer(*common), VanillaGPBOOptimizer(*common),
                  LLMOnlyOptimizer(*common, agent), CFLLMBOOptimizer(*common, agent, n_llm=20)]
    for optimizer in optimizers:
        rows = optimizer.run()
        assert len(rows) == 10
        assert [row["iter"] for row in rows] == list(range(1, 11))
        assert list(rows[0].keys()) == CSV_COLUMNS
        if isinstance(optimizer, CFLLMBOOptimizer):
            assert optimizer.n_llm == 3  # CLAUDE.md proportional scaling: max(3, 10 // 3)


def test_penalized_surrogate_target_uses_valid_baseline_and_severity():
    space, evaluator, agent = setup_components()
    optimizer = RandomSearchOptimizer(space, evaluator, "resnet50_conv2d", 42, 2)
    valid = __import__("src.design_space", fromlist=["DesignConfig"]).DesignConfig(
        1, 1, 1, 1, 1, 1, "MNK", 8, 8, 2048, 1024)
    invalid = __import__("src.design_space", fromlist=["DesignConfig"]).DesignConfig(
        16, 16, 16, 1, 1, 1, "MNK", 8, 8, 64, 32)
    optimizer._evaluate(valid, 1)
    optimizer._evaluate(invalid, 2)
    targets = optimizer._surrogate_targets()
    import math
    baseline = math.log10(optimizer.history[0]["edp"])
    severity = evaluator.evaluate(invalid).violation_severity
    assert targets[0] == baseline
    assert targets[1] == baseline + 1.5 * max(0.1, severity)


def test_random_optimizer_is_deterministic_for_same_seed():
    space_a, evaluator_a, _ = setup_components()
    space_b, evaluator_b, _ = setup_components()
    a = RandomSearchOptimizer(space_a, evaluator_a, "resnet50_conv2d", 123, 5).run()
    b = RandomSearchOptimizer(space_b, evaluator_b, "resnet50_conv2d", 123, 5).run()
    assert [row["x_config"] for row in a] == [row["x_config"] for row in b]


def test_external_llm_out_of_domain_response_falls_back(monkeypatch):
    space, _, agent = setup_components()
    agent.provider = "openai"
    monkeypatch.setattr(agent, "_request_json", lambda prompt: {
        "TM1": 1, "TN1": 1, "TK1": 1, "TM2": 1, "TN2": 1, "TK2": 1,
        "loop_order": "MNK", "PX": 999, "PY": 999,
        "B_L1_bytes": 64, "B_L2_kb": 32,
    })
    import numpy as np
    candidate = agent.propose(np.random.default_rng(9), [], [])
    assert space.contains(candidate)
