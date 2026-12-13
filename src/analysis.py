"""Experiment aggregation and optional publication-figure generation."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .optimizers import CSV_COLUMNS


def load_results(paths: Iterable[str | Path]) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in paths if Path(path).exists()]
    if not frames:
        return pd.DataFrame(columns=CSV_COLUMNS)
    data = pd.concat(frames, ignore_index=True)
    missing = [column for column in CSV_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"CSV tidak memenuhi schema; kolom hilang: {missing}")
    return data[CSV_COLUMNS]


def summarize_results(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        return pd.DataFrame(columns=["method", "workload", "valid_mapping_ratio_pct",
                                     "best_edp_mean", "best_edp_std"])
    rows = []
    for (method, workload, seed), group in data.groupby(["method", "workload", "seed"]):
        valid = group[group["valid_flag"].astype(bool)]
        rows.append({"method": method, "workload": workload, "seed": seed,
                     "valid_mapping_ratio_pct": 100.0 * len(valid) / len(group),
                     "best_edp": valid["edp"].min() if not valid.empty else np.nan})
    per_seed = pd.DataFrame(rows)
    return (per_seed.groupby(["method", "workload"], as_index=False)
            .agg(valid_mapping_ratio_mean=("valid_mapping_ratio_pct", "mean"),
                 valid_mapping_ratio_std=("valid_mapping_ratio_pct", "std"),
                 best_edp_mean=("best_edp", "mean"), best_edp_std=("best_edp", "std")))


def convergence_curve(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, workload, seed), group in data.groupby(["method", "workload", "seed"]):
        best = np.inf
        for _, record in group.sort_values("iter").iterrows():
            if bool(record["valid_flag"]):
                best = min(best, float(record["edp"]))
            rows.append({"method": method, "workload": workload, "seed": seed,
                         "iter": int(record["iter"]), "best_edp_so_far": best if np.isfinite(best) else np.nan})
    return pd.DataFrame(rows)


def generate_figures(data: pd.DataFrame, output_dir: str | Path) -> list[Path]:
    """Create convergence and valid-ratio plots; matplotlib is imported lazily."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Install matplotlib untuk menghasilkan publication plots") from exc
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    curve = convergence_curve(data)
    if not curve.empty:
        fig, ax = plt.subplots()
        for method, group in curve.groupby("method"):
            mean = group.groupby("iter")["best_edp_so_far"].mean()
            ax.plot(mean.index, mean.values, label=method)
        ax.set(xlabel="Simulation iteration", ylabel="Best EDP so far", yscale="log")
        ax.legend(); fig.tight_layout()
        path = output / "convergence.png"; fig.savefig(path, dpi=200); plt.close(fig); created.append(path)
    summary = summarize_results(data)
    if not summary.empty:
        fig, ax = plt.subplots()
        for workload, group in summary.groupby("workload"):
            ax.plot(group["method"], group["valid_mapping_ratio_mean"], marker="o", label=workload)
        ax.set(xlabel="Method", ylabel="Valid Mapping Ratio (%)", ylim=(0, 100))
        ax.legend(); fig.tight_layout()
        path = output / "valid_mapping_ratio.png"; fig.savefig(path, dpi=200); plt.close(fig); created.append(path)
    return created
