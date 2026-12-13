"""Analisis diuji dengan CSV buatan yang jawabannya diketahui."""
import numpy as np
import pandas as pd
import pytest

from src.analysis import (aggregate_convergence, convergence_curve, generate_figures,
                          load_results, run_analysis, run_metrics, statistical_tests,
                          summarize_results)
from src.optimizers import CSV_COLUMNS

METHODS = ("random", "vanilla_gp_bo", "llm_only", "llm_bo_nofb", "cf_llm_bo")


def row(method, seed, it, edp, workload="w", repair=False):
    valid = edp is not None
    return {"method": method, "workload": workload, "seed": seed, "iter": it,
            "x_config": "{}", "valid_flag": valid,
            "error_reason": "" if valid else "L1_RF_OVERFLOW",
            "energy_uJ": 1.0 if valid else None, "latency_cycles": edp,
            "area_mm2": 0.1, "edp": edp, "backend": "analytical_v2", "is_repair": repair}


def known():
    return pd.DataFrame([
        row("cf_llm_bo", 1, 1, None), row("cf_llm_bo", 1, 2, 100.0, repair=True),
        row("cf_llm_bo", 1, 3, None, repair=True), row("cf_llm_bo", 1, 4, 10.0),
        row("cf_llm_bo", 2, 1, 1000.0), row("cf_llm_bo", 2, 2, None),
        row("cf_llm_bo", 2, 3, None, repair=True), row("cf_llm_bo", 2, 4, None),
    ])


def test_per_run_metrics():
    runs = run_metrics(known()).set_index("seed")
    assert runs.loc[1, "vmr_pct"] == 50.0 and runs.loc[2, "vmr_pct"] == 25.0
    assert runs.loc[1, "best_edp"] == 10.0 and runs.loc[2, "best_edp"] == 1000.0
    assert runs.loc[1, "first_valid_iter"] == 2
    assert runs.loc[1, "repair_rate"] == 0.5 and runs.loc[2, "repair_rate"] == 0.0


def test_summary_values_and_gap():
    summary = summarize_results(known(), reference={"w": 5.0}).iloc[0]
    assert summary["valid_mapping_ratio_mean"] == 37.5
    assert summary["best_edp_median"] == 505.0
    assert (summary["best_edp_q1"], summary["best_edp_q3"]) == (257.5, 752.5)
    assert summary["repair_rate"] == pytest.approx(1 / 3)
    assert summary["gap_to_reference"] == 101.0
    assert summary["n_runs_without_valid"] == 0


def test_reference_better_than_observed_is_required():
    with pytest.raises(ValueError):
        summarize_results(known(), reference={"w": 50.0})


def test_csv_without_extra_columns_still_works():
    data = known()[CSV_COLUMNS[:11]]
    assert np.isnan(summarize_results(data).iloc[0]["repair_rate"])


def test_convergence_is_blank_while_a_run_has_no_valid_point():
    curve = aggregate_convergence(known()).set_index("iter")
    assert np.isnan(curve.loc[1, "median_log10_edp"])
    assert curve.loc[1, "n_runs_without_valid"] == 1
    assert curve.loc[2, "median_log10_edp"] == 2.5  # median(log10 100, log10 1000)
    assert curve.loc[4, "median_log10_edp"] == 2.0
    assert convergence_curve(known()).shape[0] == 8


def test_wilcoxon_with_holm():
    rows = []
    for seed in range(6):
        for index, method in enumerate(METHODS):
            base = 10.0 if method == "cf_llm_bo" else 100.0 + 10 * index + seed
            rows.append(row(method, seed, 1, base))
    stats = statistical_tests(pd.DataFrame(rows))
    edp = stats[stats["metric"] == "best_edp"]
    assert len(edp) == 4 and set(edp["n_pairs"]) == {6}
    assert edp["p_value"].tolist() == pytest.approx([2 / 64] * 4)
    assert edp["p_holm"].tolist() == pytest.approx([8 / 64] * 4)
    vmr = stats[stats["metric"] == "vmr_pct"]  # semua selisih nol
    assert vmr["p_value"].tolist() == [1.0] * 4


@pytest.mark.parametrize("broken", [
    lambda d: d.assign(backend=["timeloop"] + ["analytical_v2"] * (len(d) - 1)),
    lambda d: pd.concat([d, d.iloc[:1]]),
    lambda d: d.iloc[:-1],
])
def test_rejects_mixed_backend_duplicates_and_incomplete_runs(broken):
    with pytest.raises(ValueError):
        summarize_results(broken(known()))


def test_load_parses_flags_and_requires_files(tmp_path):
    path = tmp_path / "a.csv"
    known().to_csv(path, index=False)
    assert load_results([path])["valid_flag"].sum() == 3
    with pytest.raises(FileNotFoundError):
        load_results([tmp_path / "hilang.csv"])


def test_run_analysis_writes_outputs(tmp_path):
    path = tmp_path / "a.csv"
    known().to_csv(path, index=False)
    created = run_analysis([path], tmp_path / "out")
    names = {p.name for p in created}
    assert {"summary.csv", "stats.csv", "convergence_w.png",
            "valid_mapping_ratio.png", "repair_rate.png"} <= names
    assert generate_figures(known()[CSV_COLUMNS[:11]], tmp_path / "old")
