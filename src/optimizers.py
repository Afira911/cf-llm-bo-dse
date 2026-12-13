
"""Four controlled optimization strategies sharing one evaluator and log contract."""
from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

from .design_space import DesignConfig, DesignSpace
from .llm_agent import ConstraintFeedbackLLMAgent
from .timeloop_wrapper import EvalResult, TimeloopEvaluator


CSV_COLUMNS = [
    "method", "workload", "seed", "iter", "x_config", "valid_flag",
    "error_reason", "energy_uJ", "latency_cycles", "area_mm2", "edp"
]


class BaseOptimizer(ABC):
    def __init__(
        self,
        design_space: DesignSpace,
        evaluator: TimeloopEvaluator,
        workload_id: str,
        seed: int,
        n_sim: int,
        llm_agent: ConstraintFeedbackLLMAgent | None = None,
    ) -> None:
        if n_sim <= 0:
            raise ValueError("n_sim harus lebih besar dari 0")

        self.design_space = design_space
        self.evaluator = evaluator
        self.workload_id = workload_id
        self.seed = seed
        self.n_sim = n_sim
        self.rng = np.random.default_rng(seed)
        self.llm_agent = llm_agent

        self.history: list[dict[str, Any]] = []
        self.feedback_buffer: list[tuple[dict[str, Any], str]] = []

        # Severity disimpan dari evaluasi pertama, bukan dihitung ulang.
        self.violation_severities: list[float] = []

        # Mencegah konfigurasi yang sama dievaluasi dua kali
        # dalam satu optimizer.
        self.seen_configs: set[tuple[Any, ...]] = set()

    @property
    @abstractmethod
    def method_name(self) -> str:
        ...

    @staticmethod
    def _config_key(config: DesignConfig) -> tuple[Any, ...]:
        return tuple(config.to_dict().values())

    def _sample_unseen(self, max_attempts: int = 10000) -> DesignConfig:
        """Sample a configuration that has not been evaluated yet."""
        for _ in range(max_attempts):
            candidate = self.design_space.sample(self.rng)
            if self._config_key(candidate) not in self.seen_configs:
                return candidate

        raise RuntimeError(
            f"{self.method_name}: tidak menemukan konfigurasi baru "
            f"setelah {max_attempts} percobaan"
        )

    def _ensure_unseen(self, candidate: DesignConfig) -> DesignConfig:
        """Replace a repeated candidate with a new unseen configuration."""
        if not self.design_space.contains(candidate):
            raise ValueError(
                f"{self.method_name}: kandidat berada di luar design space"
            )

        if self._config_key(candidate) not in self.seen_configs:
            return candidate

        return self._sample_unseen()

    def _unseen_candidate_pool(self, count: int = 2000) -> list[DesignConfig]:
        """Generate a BO candidate pool excluding previously evaluated points."""
        pool = self.design_space.candidates(
            count,
            seed=int(self.rng.integers(0, 2**31 - 1)),
        )

        unseen = [
            candidate
            for candidate in pool
            if self._config_key(candidate) not in self.seen_configs
        ]

        if unseen:
            return unseen

        # Fallback apabila seluruh kandidat dalam pool sudah pernah diuji.
        return [self._sample_unseen()]

    def _evaluate(self, config: DesignConfig, iteration: int) -> None:
        key = self._config_key(config)

        if key in self.seen_configs:
            raise RuntimeError(
                f"{self.method_name}: konfigurasi duplikat terdeteksi "
                f"pada iterasi {iteration}"
            )

        result: EvalResult = self.evaluator.evaluate(config)

        row = {
            "method": self.method_name,
            "workload": self.workload_id,
            "seed": self.seed,
            "iter": iteration,
            "x_config": json.dumps(config.to_dict(), sort_keys=True),
            "valid_flag": result.valid,
            "error_reason": result.error_reason,
            "energy_uJ": result.energy_uJ,
            "latency_cycles": result.latency_cycles,
            "area_mm2": result.area_mm2,
            "edp": result.edp,
        }

        self.history.append(row)
        self.violation_severities.append(
            float(result.violation_severity)
        )
        self.seen_configs.add(key)

        if not result.valid:
            self.feedback_buffer.append(
                (config.to_dict(), result.error_reason)
            )

    def _valid_rows(self) -> list[dict[str, Any]]:
        return [
            row for row in self.history
            if row["valid_flag"]
        ]

    def _top_valid(self, k: int = 5) -> list[dict[str, Any]]:
        return sorted(
            self._valid_rows(),
            key=lambda row: float(row["edp"]),
        )[:k]

    def _surrogate_targets(self) -> np.ndarray:
        """
        Recompute penalized targets from history without reevaluating
        configurations. Violation severity comes from the original evaluation.
        """
        valid = self._valid_rows()

        baseline = max(
            (
                math.log10(float(row["edp"]))
                for row in valid
            ),
            default=8.0,
        )

        targets: list[float] = []

        for index, row in enumerate(self.history):
            if row["valid_flag"]:
                targets.append(math.log10(float(row["edp"])))
            else:
                severity = self.violation_severities[index]
                targets.append(
                    baseline + 1.5 * max(0.1, severity)
                )

        return np.asarray(targets, dtype=float)

    def _gp_candidate(self) -> DesignConfig:
        pool = self._unseen_candidate_pool()

        if len(self.history) < 3:
            return pool[0]

        observed_configs = [
            DesignConfig.from_mapping(json.loads(row["x_config"]))
            for row in self.history
        ]

        x_obs = self.design_space.encode(observed_configs)
        x_pool = self.design_space.encode(pool)
        y = self._surrogate_targets()

        kernel = Matern(nu=2.5) + WhiteKernel(noise_level=1e-5)

        gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            random_state=self.seed,
            n_restarts_optimizer=0,
        )

        gp.fit(x_obs, y)
        mu, sigma = gp.predict(x_pool, return_std=True)

        valid_y = [
            math.log10(float(row["edp"]))
            for row in self._valid_rows()
        ]

        y_best = min(valid_y) if valid_y else float(np.min(y))

        improvement = y_best - mu - 0.01

        z = np.divide(
            improvement,
            sigma,
            out=np.zeros_like(improvement),
            where=sigma > 1e-12,
        )

        ei = improvement * norm.cdf(z) + sigma * norm.pdf(z)
        ei = np.maximum(ei, 0.0)

        return pool[int(np.argmax(ei))]

    def _constrained_gp_candidate(self) -> DesignConfig:
        pool = self._unseen_candidate_pool()

        if len(self.history) < 4:
            return pool[0]

        observed_configs = [
            DesignConfig.from_mapping(json.loads(row["x_config"]))
            for row in self.history
        ]

        x_obs = self.design_space.encode(observed_configs)
        x_pool = self.design_space.encode(pool)
        y = self._surrogate_targets()

        gp = GaussianProcessRegressor(
            kernel=Matern(nu=2.5) + WhiteKernel(noise_level=1e-5),
            normalize_y=True,
            random_state=self.seed,
        )

        gp.fit(x_obs, y)
        mu, sigma = gp.predict(x_pool, return_std=True)

        valid_y = [
            math.log10(float(row["edp"]))
            for row in self._valid_rows()
        ]

        y_best = min(valid_y) if valid_y else float(np.min(y))

        improvement = y_best - mu - 0.01

        z = np.divide(
            improvement,
            sigma,
            out=np.zeros_like(improvement),
            where=sigma > 1e-12,
        )

        ei = improvement * norm.cdf(z) + sigma * norm.pdf(z)
        ei = np.maximum(ei, 0.0)

        labels = np.asarray(
            [int(row["valid_flag"]) for row in self.history]
        )

        if len(np.unique(labels)) < 2:
            p_valid = np.full(
                len(pool),
                0.75 if labels[0] == 1 else 0.25,
            )
        else:
            classifier = RandomForestClassifier(
                n_estimators=100,
                min_samples_leaf=2,
                random_state=self.seed,
                class_weight="balanced",
            )

            classifier.fit(x_obs, labels)

            class_index = list(classifier.classes_).index(1)
            p_valid = classifier.predict_proba(x_pool)[:, class_index]

        acquisition = ei * p_valid

        return pool[int(np.argmax(acquisition))]

    @abstractmethod
    def run(self) -> list[dict[str, Any]]:
        ...


class RandomSearchOptimizer(BaseOptimizer):
    method_name = "random"

    def run(self) -> list[dict[str, Any]]:
        for i in range(1, self.n_sim + 1):
            candidate = self._sample_unseen()
            self._evaluate(candidate, i)

        return self.history


class VanillaGPBOOptimizer(BaseOptimizer):
    method_name = "vanilla_gp_bo"

    def __init__(
        self,
        *args: Any,
        n_init: int = 10,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)

        if n_init <= 0:
            raise ValueError("n_init harus lebih besar dari 0")

        self.n_init = min(n_init, self.n_sim)

    def run(self) -> list[dict[str, Any]]:
        for i in range(1, self.n_sim + 1):
            if i <= self.n_init:
                candidate = self._sample_unseen()
            else:
                candidate = self._gp_candidate()

            self._evaluate(candidate, i)

        return self.history


class LLMOnlyOptimizer(BaseOptimizer):
    method_name = "llm_only"

    def run(self) -> list[dict[str, Any]]:
        assert self.llm_agent is not None

        for i in range(1, self.n_sim + 1):
            proposed = self.llm_agent.propose(
                self.rng,
                self._top_valid(),
                self.feedback_buffer[-5:],
            )

            candidate = self._ensure_unseen(proposed)
            self._evaluate(candidate, i)

        return self.history


class CFLLMBOOptimizer(BaseOptimizer):
    method_name = "cf_llm_bo"

    def __init__(
        self,
        *args: Any,
        n_llm: int = 20,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)

        if n_llm < 0:
            raise ValueError("n_llm tidak boleh negatif")

        self.n_llm = min(
            n_llm,
            max(3, self.n_sim // 3)
        )

    def run(self) -> list[dict[str, Any]]:
        assert self.llm_agent is not None

        for i in range(1, self.n_sim + 1):
            if i <= self.n_llm:
                proposed = self.llm_agent.propose(
                    self.rng,
                    self._top_valid(),
                    self.feedback_buffer[-5:],
                )
                candidate = self._ensure_unseen(proposed)
            else:
                candidate = self._constrained_gp_candidate()

            self._evaluate(candidate, i)

        return self.history
