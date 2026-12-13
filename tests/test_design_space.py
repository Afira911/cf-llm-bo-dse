import numpy as np
import pytest

from src.design_space import DesignConfig, DesignSpace, divisors, factor_consistent


def test_divisors_are_complete_and_sorted():
    assert divisors(12) == (1, 2, 3, 4, 6, 12)
    with pytest.raises(ValueError):
        divisors(0)


def test_sampled_configs_are_factor_consistent():
    space = DesignSpace(3136, 128, 1152)
    rng = np.random.default_rng(42)
    for _ in range(100):
        assert factor_consistent(space.sample(rng), 3136, 128, 1152)


def test_encoder_has_eleven_features():
    space = DesignSpace(3136, 128, 1152)
    cfg = space.sample(np.random.default_rng(7))
    assert space.encode([cfg]).shape == (1, 11)


def test_factor_consistency_rejects_invalid_pair():
    cfg = DesignConfig(3, 1, 1, 1, 1, 1, "MNK", 8, 8, 64, 32)
    assert not factor_consistent(cfg, 3136, 128, 1152)


def test_contains_rejects_out_of_domain_llm_values():
    space = DesignSpace(3136, 128, 1152)
    invalid = DesignConfig(1, 1, 1, 1, 1, 1, "MNK", 128, 64, 64, 32)
    assert not space.contains(invalid)
