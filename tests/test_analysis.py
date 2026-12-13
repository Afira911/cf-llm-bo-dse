import pandas as pd

from src.analysis import convergence_curve, summarize_results
from src.optimizers import CSV_COLUMNS


def test_summary_and_convergence():
    rows = [dict(zip(CSV_COLUMNS, ["random", "w", 42, 1, "{}", True, "", 1.0, 2.0, 0.1, 2.0])),
            dict(zip(CSV_COLUMNS, ["random", "w", 42, 2, "{}", False, "L1_RF_OVERFLOW", None, None, 0.1, None]))]
    data = pd.DataFrame(rows, columns=CSV_COLUMNS)
    summary = summarize_results(data)
    assert summary.iloc[0]["valid_mapping_ratio_mean"] == 50.0
    curve = convergence_curve(data)
    assert len(curve) == 2
    assert curve.iloc[1]["best_edp_so_far"] == 2.0
