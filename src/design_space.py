"""Discrete, factor-consistent design-space definitions."""
from __future__ import annotations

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

    def encode(self, configs: Iterable[DesignConfig]) -> np.ndarray:
        """Encode 11 parameters to [0,1] features using workload-aware scales."""
        rows = []
        maxima = np.array([self.M, self.N, self.K, self.M, self.N, self.K,
                           5, 64, 32, 2048, 1024], dtype=float)
        for cfg in configs:
            loop = LOOP_ORDERS.index(cfg.loop_order) if cfg.loop_order in LOOP_ORDERS else 0
            values = np.array([cfg.TM1, cfg.TN1, cfg.TK1, cfg.TM2, cfg.TN2, cfg.TK2,
                               loop + 1, cfg.PX, cfg.PY, cfg.B_L1_bytes, cfg.B_L2_kb], dtype=float)
            rows.append(np.clip(values / maxima, 0.0, 1.0))
        return np.vstack(rows) if rows else np.empty((0, 11), dtype=float)
