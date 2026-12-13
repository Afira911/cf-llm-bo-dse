"""Metrik, statistik, dan grafik eksperimen (PRD §10, §11).

Pemakaian:
    python -m src.analysis results/master_benchmark_log.csv \\
        --reference results/reference_optimum.json --out results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

BASE_COLUMNS = ["method", "workload", "seed", "iter", "x_config", "valid_flag",
                "error_reason", "energy_uJ", "latency_cycles", "area_mm2", "edp"]
TARGET_METHOD = "cf_llm_bo"
BASELINES = ("random", "vanilla_gp_bo", "llm_only", "llm_bo_nofb")
TEST_METRICS = ("best_edp", "vmr_pct", "repair_rate")
RUN_KEYS = ["method", "workload", "seed"]


def _as_bool(column: pd.Series) -> pd.Series:
    text = column.astype(str).str.strip().str.lower()
    mapped = text.map({"true": True, "false": False, "1": True, "0": False})
    if mapped.isna().any():
        raise ValueError(f"Nilai boolean tidak dikenal di kolom {column.name}")
    return mapped.astype(bool)


def _validate(data: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in BASE_COLUMNS if c not in data.columns]
    if missing:
        raise ValueError(f"CSV tidak memenuhi schema; kolom hilang: {missing}")
    if "backend" in data.columns and data["backend"].nunique(dropna=False) > 1:
        raise ValueError("Satu benchmark harus satu backend (PRD §6)")
    if data.duplicated(RUN_KEYS + ["iter"]).any():
        raise ValueError("Ada baris ganda untuk method/workload/seed/iter")
    lengths = data.groupby(RUN_KEYS).size()
    if lengths.groupby("workload").nunique().gt(1).any():
        raise ValueError(f"Ada run tidak lengkap:\n{lengths}")
    data = data.copy()
    data["valid_flag"] = _as_bool(data["valid_flag"])
    if "is_repair" in data.columns:
        data["is_repair"] = _as_bool(data["is_repair"])
    return data


def load_results(paths: Iterable[str | Path]) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in paths]
    if not frames:
        raise ValueError("Tidak ada file CSV yang diberikan")
    return _validate(pd.concat(frames, ignore_index=True))


def run_metrics(data: pd.DataFrame) -> pd.DataFrame:
    """Satu baris per run (method, workload, seed)."""
    rows = []
    for (method, workload, seed), run in _validate(data).groupby(RUN_KEYS):
        valid = run[run["valid_flag"]]
        repairs = run[run["is_repair"]] if "is_repair" in run.columns else run.iloc[0:0]
        rows.append({
            "method": method, "workload": workload, "seed": seed, "n_evals": len(run),
            "vmr_pct": 100.0 * len(valid) / len(run),
            "best_edp": float(valid["edp"].min()) if len(valid) else np.nan,
            "first_valid_iter": float(valid["iter"].min()) if len(valid) else np.nan,
            "repair_attempts": len(repairs),
            "repair_valid": int(repairs["valid_flag"].sum()),
            "repair_rate": repairs["valid_flag"].mean() if len(repairs) else np.nan,
        })
    return pd.DataFrame(rows)


def summarize_results(data: pd.DataFrame,
                      reference: Mapping[str, float] | None = None) -> pd.DataFrame:
    """Ringkasan per method dan workload. ``reference``: EDP optimum per workload."""
    if reference and ("backend" not in data.columns
                      or set(data["backend"]) != {"analytical_v2"}):
        raise ValueError("Gap ke referensi hanya berlaku untuk backend analytical_v2")
    rows = []
    for (method, workload), group in run_metrics(data).groupby(["method", "workload"]):
        best = group["best_edp"].dropna()
        attempts = int(group["repair_attempts"].sum())
        gap = np.nan
        if reference and len(best):
            optimum = float(reference[workload])
            if best.min() < optimum * (1 - 1e-9):
                raise ValueError(f"EDP {best.min()} di bawah referensi {optimum} "
                                 f"({workload}): referensi usang atau evaluator berbeda")
            gap = best.median() / optimum
        rows.append({
            "method": method, "workload": workload, "n_runs": len(group),
            "valid_mapping_ratio_mean": group["vmr_pct"].mean(),
            "valid_mapping_ratio_median": group["vmr_pct"].median(),
            "best_edp_median": best.median(),
            "best_edp_q1": best.quantile(0.25), "best_edp_q3": best.quantile(0.75),
            "n_runs_without_valid": int(group["best_edp"].isna().sum()),
            "first_valid_iter_median": group["first_valid_iter"].median(),
            "repair_attempts": attempts,
            "repair_rate": group["repair_valid"].sum() / attempts if attempts else np.nan,
            "gap_to_reference": gap,
        })
    return pd.DataFrame(rows)


def convergence_curve(data: pd.DataFrame) -> pd.DataFrame:
    """Best-so-far EDP per run; NaN selama run belum punya titik valid."""
    ordered = _validate(data).sort_values(RUN_KEYS + ["iter"])
    ordered["valid_edp"] = ordered["edp"].where(ordered["valid_flag"]).astype(float)
    filled = ordered["valid_edp"].fillna(np.inf)
    best = filled.groupby([ordered[k] for k in RUN_KEYS]).cummin()
    out = ordered[RUN_KEYS + ["iter"]].copy()
    out["best_edp_so_far"] = best.replace(np.inf, np.nan)
    return out.reset_index(drop=True)


def aggregate_convergence(data: pd.DataFrame) -> pd.DataFrame:
    """Median dan IQR log10(best-so-far) antar seed, terpisah per workload.

    Iterasi yang masih punya run tanpa titik valid dibiarkan kosong, karena median
    dari run yang tersisa akan bias; jumlah run terdampak dicatat.
    """
    rows = []
    for (method, workload, it), group in convergence_curve(data).groupby(
            ["method", "workload", "iter"]):
        values = np.log10(group["best_edp_so_far"].to_numpy(dtype=float))
        missing = int(np.isnan(values).sum())
        q1, median, q3 = (np.full(3, np.nan) if missing
                          else np.percentile(values, [25, 50, 75]))
        rows.append({"method": method, "workload": workload, "iter": it,
                     "median_log10_edp": median, "q1_log10_edp": q1, "q3_log10_edp": q3,
                     "n_runs": len(values), "n_runs_without_valid": missing})
    return pd.DataFrame(rows)


def _holm(p_values: np.ndarray) -> np.ndarray:
    adjusted = np.full(len(p_values), np.nan)
    order = [i for i in np.argsort(p_values) if np.isfinite(p_values[i])]
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def statistical_tests(data: pd.DataFrame) -> pd.DataFrame:
    """Wilcoxon signed-rank berpasangan per seed: cf_llm_bo vs 4 pembanding.

    Koreksi Holm diterapkan per (workload, metrik). Pasangan dengan nilai kosong
    dibuang dan jumlahnya dilaporkan.
    """
    runs = run_metrics(data)
    rows: list[dict] = []
    for workload, group in runs.groupby("workload"):
        for metric in TEST_METRICS:
            table = group.pivot(index="seed", columns="method", values=metric)
            family = []
            for baseline in BASELINES:
                if TARGET_METHOD not in group["method"].values or baseline not in group["method"].values:
                    continue
                pairs = table.reindex(columns=[TARGET_METHOD, baseline]).dropna()
                diff = (pairs[TARGET_METHOD] - pairs[baseline]).to_numpy(dtype=float)
                statistic, p_value = np.nan, np.nan
                if len(diff) and np.allclose(diff, 0.0):
                    statistic, p_value = 0.0, 1.0
                elif len(diff):
                    statistic, p_value = wilcoxon(diff)
                family.append({
                    "workload": workload, "metric": metric, "comparison": baseline,
                    "n_pairs": len(diff), "n_dropped": len(table) - len(diff),
                    "median_diff": np.median(diff) if len(diff) else np.nan,
                    "statistic": statistic, "p_value": p_value})
            adjusted = _holm(np.array([r["p_value"] for r in family], dtype=float))
            rows.extend({**r, "p_holm": p} for r, p in zip(family, adjusted))
    return pd.DataFrame(rows, columns=["workload", "metric", "comparison", "n_pairs",
                                       "n_dropped", "median_diff", "statistic",
                                       "p_value", "p_holm"])


def generate_figures(data: pd.DataFrame, output_dir: str | Path) -> list[Path]:
    """Konvergensi per workload, VMR, dan repair rate."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Install matplotlib untuk menghasilkan publication plots") from exc
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    def save(fig: "plt.Figure", name: str) -> None:
        fig.tight_layout()
        fig.savefig(output / name, dpi=200)
        plt.close(fig)
        created.append(output / name)

    for workload, curve in aggregate_convergence(data).groupby("workload"):
        fig, ax = plt.subplots()
        for method, group in curve.groupby("method"):
            line, = ax.plot(group["iter"], group["median_log10_edp"], label=method)
            ax.fill_between(group["iter"], group["q1_log10_edp"], group["q3_log10_edp"],
                            color=line.get_color(), alpha=0.15, linewidth=0)
        ax.set(title=workload, xlabel="Evaluasi", ylabel="log10 EDP terbaik (median, IQR)")
        ax.legend()
        save(fig, f"convergence_{workload}.png")

    summary = summarize_results(data)
    for column, name, label, top in (
            ("valid_mapping_ratio_median", "valid_mapping_ratio.png", "VMR median (%)", 100),
            ("repair_rate", "repair_rate.png", "Repair rate", 1)):
        table = summary.pivot(index="method", columns="workload", values=column)
        if table.isna().all().all():
            continue
        fig, ax = plt.subplots(figsize=(8, 4.5))
        table.plot.bar(ax=ax, rot=20)
        ax.set(xlabel="", ylabel=label, ylim=(0, top))
        save(fig, name)
    return created


def run_analysis(paths: Iterable[str | Path], output_dir: str | Path,
                 reference_path: str | Path | None = None) -> list[Path]:
    """Tulis summary.csv, stats.csv, convergence.csv, dan grafik."""
    data = load_results(paths)
    reference = None
    if reference_path:
        report = json.loads(Path(reference_path).read_text(encoding="utf-8"))
        reference = {name: item["edp"] for name, item in report["workloads"].items()}
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tables = {"summary.csv": summarize_results(data, reference),
              "stats.csv": statistical_tests(data),
              "convergence.csv": aggregate_convergence(data)}
    for name, table in tables.items():
        table.to_csv(output / name, index=False)
    return [output / name for name in tables] + generate_figures(data, output)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+")
    parser.add_argument("--out", default="results")
    parser.add_argument("--reference", help="reference_optimum.json (hanya analytical_v2)")
    args = parser.parse_args(argv)
    for path in run_analysis(args.csv, args.out, args.reference):
        print(path)


if __name__ == "__main__":
    main()
