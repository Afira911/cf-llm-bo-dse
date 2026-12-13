"""Discrete, factor-consistent design-space definitions."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from itertools import product
from typing import Iterable, Mapping

import numpy as np

LOOP_ORDERS = ("MNK", "MKN", "NMK", "NKM", "KMN", "KNM")
DEFAULT_PE_MESHES = ((8, 8), (16, 8), (16, 16), (32, 16), (32, 32), (64, 32))
DEFAULT_L1 = (64, 128, 256, 512, 1024, 2048)
DEFAULT_L2 = (32, 64, 128, 256, 512, 1024)


@dataclass(frozen=True)
class DesignConfig:
    TM1: int
    TN1: int
    TK1: int
    TM2: int
    TN2: int
    TK2: int
    loop_order: str
    PX: int
    PY: int
    B_L1_bytes: int
    B_L2_kb: int

    def to_dict(self) -> dict[str, int | str]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> "DesignConfig":
        return cls(**{name: values[name] for name in cls.__dataclass_fields__})  # type: ignore[arg-type]


def divisors(value: int) -> tuple[int, ...]:
    """Return positive integer divisors in ascending order."""
    if not isinstance(value, int) or value <= 0:
        raise ValueError("value harus berupa integer positif")
    low, high = [], []
    i = 1
    while i * i <= value:
        if value % i == 0:
            low.append(i)
            if i != value // i:
                high.append(value // i)
        i += 1
    return tuple(low + high[::-1])


def factor_consistent(config: DesignConfig, M: int, N: int, K: int) -> bool:
    return (
        config.TM1 > 0 and config.TM2 > 0 and M % (config.TM1 * config.TM2) == 0
        and config.TN1 > 0 and config.TN2 > 0 and N % (config.TN1 * config.TN2) == 0
        and config.TK1 > 0 and config.TK2 > 0 and K % (config.TK1 * config.TK2) == 0
    )


def validate_config(config: DesignConfig, M: int, N: int, K: int) -> list[str]:
    errors: list[str] = []
    if not factor_consistent(config, M, N, K):
        errors.append("FACTOR_DIVISIBILITY_ERROR")
    if config.loop_order not in LOOP_ORDERS:
        errors.append("INVALID_LOOP_ORDER")
    numeric = (config.TM1, config.TN1, config.TK1, config.TM2, config.TN2,
               config.TK2, config.PX, config.PY, config.B_L1_bytes, config.B_L2_kb)
    if any(not isinstance(v, int) or v <= 0 for v in numeric):
        errors.append("NON_POSITIVE_PARAMETER")
    return errors


class DesignSpace:
    """Generate and encode candidates without violating tiling divisibility."""
    def __init__(self, M: int, N: int, K: int,
                 pe_meshes: Iterable[tuple[int, int]] = DEFAULT_PE_MESHES,
                 l1_capacities: Iterable[int] = DEFAULT_L1,
                 l2_capacities: Iterable[int] = DEFAULT_L2) -> None:
        if min(M, N, K) <= 0:
            raise ValueError("Dimensi workload harus positif")
        self.M, self.N, self.K = M, N, K
        self.pe_meshes = tuple(tuple(x) for x in pe_meshes)
        self.l1_capacities = tuple(l1_capacities)
        self.l2_capacities = tuple(l2_capacities)
        self._pool: list[DesignConfig] | None = None

    def sample(self, rng: np.random.Generator) -> DesignConfig:
        def pair_choices(dimension: int) -> list[tuple[int, int]]:
            return [(a, b) for a in divisors(dimension) for b in divisors(dimension // a)]
        m_pairs, n_pairs, k_pairs = (pair_choices(d) for d in (self.M, self.N, self.K))
        tm1, tm2 = m_pairs[int(rng.integers(len(m_pairs)))]
        tn1, tn2 = n_pairs[int(rng.integers(len(n_pairs)))]
        tk1, tk2 = k_pairs[int(rng.integers(len(k_pairs)))]
        px, py = self.pe_meshes[int(rng.integers(len(self.pe_meshes)))]
        return DesignConfig(tm1, tn1, tk1, tm2, tn2, tk2,
                            LOOP_ORDERS[int(rng.integers(len(LOOP_ORDERS)))], px, py,
                            self.l1_capacities[int(rng.integers(len(self.l1_capacities)))],
                            self.l2_capacities[int(rng.integers(len(self.l2_capacities)))])

    def candidates(self, count: int, seed: int = 0) -> list[DesignConfig]:
        if count <= 0:
            return []
        rng = np.random.default_rng(seed)
        found: dict[tuple[object, ...], DesignConfig] = {}
        attempts = 0
        while len(found) < count and attempts < count * 30:
            cfg = self.sample(rng)
            found[tuple(cfg.to_dict().values())] = cfg
            attempts += 1
        return list(found.values())

    def contains(self, config: DesignConfig) -> bool:
        """Return whether a candidate belongs to this workload's discrete domain."""
        integer_fields = (config.TM1, config.TN1, config.TK1, config.TM2, config.TN2,
                          config.TK2, config.PX, config.PY, config.B_L1_bytes, config.B_L2_kb)
        return (
            all(type(value) is int and value > 0 for value in integer_fields)
            and factor_consistent(config, self.M, self.N, self.K)
            and config.loop_order in LOOP_ORDERS
            and (config.PX, config.PY) in self.pe_meshes
            and config.B_L1_bytes in self.l1_capacities
            and config.B_L2_kb in self.l2_capacities
        )

    def describe(self) -> dict[str, object]:
        """Deskripsi domain (PRD §4) yang bisa diserialisasi ke JSON."""
        return {
            "dimensions": {"M": self.M, "N": self.N, "K": self.K},
            "tiling_rules": [f"TM1*TM2 membagi {self.M}", f"TN1*TN2 membagi {self.N}",
                             f"TK1*TK2 membagi {self.K}"],
            "loop_order": list(LOOP_ORDERS),
            "pe_mesh": [list(mesh) for mesh in self.pe_meshes],
            "B_L1_bytes": list(self.l1_capacities),
            "B_L2_kb": list(self.l2_capacities),
        }

    def encode(self, configs: Iterable[DesignConfig]) -> np.ndarray:
        """Encoder 16 fitur di [0,1] (PRD §7).

        6 log2(T)/log2(D), 6 one-hot loop_order, 4 log2 min-max (PX, PY, B_L1, B_L2).
        """
        def ratio(value: int, dimension: int) -> float:
            return math.log2(value) / math.log2(dimension) if dimension > 1 else 0.0

        def min_max(value: int, domain: Iterable[int]) -> float:
            values = tuple(domain)
            low, high = math.log2(min(values)), math.log2(max(values))
            return (math.log2(value) - low) / (high - low) if high > low else 0.0

        px_domain = [mesh[0] for mesh in self.pe_meshes]
        py_domain = [mesh[1] for mesh in self.pe_meshes]
        rows = []
        for cfg in configs:
            tiles = [ratio(cfg.TM1, self.M), ratio(cfg.TN1, self.N), ratio(cfg.TK1, self.K),
                     ratio(cfg.TM2, self.M), ratio(cfg.TN2, self.N), ratio(cfg.TK2, self.K)]
            one_hot = [float(cfg.loop_order == order) for order in LOOP_ORDERS]
            hardware = [min_max(cfg.PX, px_domain), min_max(cfg.PY, py_domain),
                        min_max(cfg.B_L1_bytes, self.l1_capacities),
                        min_max(cfg.B_L2_kb, self.l2_capacities)]
            rows.append(np.clip(tiles + one_hot + hardware, 0.0, 1.0))
        return np.vstack(rows) if rows else np.empty((0, 16), dtype=float)
