from pathlib import Path

import numpy as np
import pytest
import yaml

from src.design_space import (DEFAULT_L1, DEFAULT_L2, DEFAULT_PE_MESHES, DesignConfig,
                              DesignSpace, divisors, factor_consistent)

ROOT = Path(__file__).resolve().parents[1]
DIMS = (784, 128, 1152)


def test_divisors_are_complete_and_sorted():
    assert divisors(12) == (1, 2, 3, 4, 6, 12)
    with pytest.raises(ValueError):
        divisors(0)


def test_sampled_configs_are_factor_consistent():
    space = DesignSpace(*DIMS)
    rng = np.random.default_rng(42)
    for _ in range(100):
        assert factor_consistent(space.sample(rng), *DIMS)


def test_encoder_has_sixteen_features_in_unit_interval():
    space = DesignSpace(*DIMS)
    encoded = space.encode(space.candidates(500, seed=1))
    assert encoded.shape[1] == 16
    assert encoded.min() >= 0.0 and encoded.max() <= 1.0
    assert space.encode([]).shape == (0, 16)


def test_encoder_values_by_hand():
    space = DesignSpace(*DIMS)
    config = DesignConfig(784, 1, 1, 1, 128, 1, "NMK", 8, 32, 64, 1024)
    row = space.encode([config])[0]
    assert row[:6].tolist() == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    assert row[6:12].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    assert row[12:].tolist() == [0.0, 1.0, 0.0, 1.0]


def test_encoder_distinguishes_kmn_from_knm():
    space = DesignSpace(*DIMS)
    a = DesignConfig(1, 1, 1, 1, 1, 1, "KMN", 8, 8, 64, 32)
    b = DesignConfig(1, 1, 1, 1, 1, 1, "KNM", 8, 8, 64, 32)
    assert not np.array_equal(space.encode([a]), space.encode([b]))


def test_encoder_handles_dimension_of_one():
    space = DesignSpace(1, 8, 8)
    row = space.encode([DesignConfig(1, 1, 1, 1, 1, 1, "MNK", 8, 8, 64, 32)])[0]
    assert row[0] == 0.0 and row[3] == 0.0


def test_factor_consistency_rejects_invalid_pair():
    cfg = DesignConfig(3, 1, 1, 1, 1, 1, "MNK", 8, 8, 64, 32)
    assert not factor_consistent(cfg, *DIMS)


@pytest.mark.parametrize("change", [
    {"TM1": 3}, {"TM1": 0}, {"loop_order": "XYZ"}, {"PX": 128, "PY": 64},
    {"B_L1_bytes": 100}, {"B_L2_kb": 2048}, {"TN1": 2.0},
])
def test_contains_rejects_out_of_domain_values(change):
    space = DesignSpace(*DIMS)
    base = DesignConfig(1, 1, 1, 1, 1, 1, "MNK", 8, 8, 64, 32).to_dict()
    assert space.contains(DesignConfig.from_mapping(base))
    assert not space.contains(DesignConfig.from_mapping({**base, **change}))


def test_describe_lists_domain():
    info = DesignSpace(*DIMS).describe()
    assert info["dimensions"] == {"M": 784, "N": 128, "K": 1152}
    assert info["loop_order"] == ["MNK", "MKN", "NMK", "NKM", "KMN", "KNM"]
    assert info["pe_mesh"][-1] == [64, 32]
    assert info["B_L1_bytes"] == list(DEFAULT_L1)
    assert info["B_L2_kb"] == list(DEFAULT_L2)
    assert len(info["tiling_rules"]) == 3


def test_default_domain_matches_yaml():
    path = ROOT / "configs/arch_systolic_array.yaml"
    arch = yaml.safe_load(path.read_text(encoding="utf-8"))["architecture"]
    assert [list(m) for m in DEFAULT_PE_MESHES] == arch["supported_pe_meshes"]
    assert list(DEFAULT_L1) == arch["l1_rf_capacity_bytes"]
    assert list(DEFAULT_L2) == arch["l2_sram_capacity_kb"]
