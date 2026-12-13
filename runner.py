"""CLI entry point for CF-LLM-BO experiments."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

from src.analysis import generate_figures, summarize_results
from src.design_space import DesignSpace
from src.llm_agent import ConstraintFeedbackLLMAgent
from src.optimizers import (CSV_COLUMNS, CFLLMBOOptimizer, LLMOnlyOptimizer,
                            RandomSearchOptimizer, VanillaGPBOOptimizer)
from src.timeloop_wrapper import TimeloopEvaluator

ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "configs"
RESULT_DIR = ROOT / "results"


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def run_experiment(workload_file: str, seed: int, n_sim: int, n_llm: int,
                   backend: str, llm_provider: str,
                   gp_n_init: int = 10) -> list[dict]:
    workload_data = load_yaml(CONFIG_DIR / workload_file)["workload"]
    arch_path = CONFIG_DIR / "arch_systolic_array.yaml"
    design_space = DesignSpace(
        workload_data["M"], workload_data["N"], workload_data["K"])
    evaluator = TimeloopEvaluator(arch_path, workload_data, backend=backend)
    # The same agent implementation is injected into both LLM-based methods.
    agent = ConstraintFeedbackLLMAgent(design_space, provider=llm_provider)
    optimizers = [
        RandomSearchOptimizer(design_space, evaluator,
                              workload_data["id"], seed, n_sim),
        VanillaGPBOOptimizer(
            design_space, evaluator, workload_data["id"], seed, n_sim,
            n_init=gp_n_init
        ),
        LLMOnlyOptimizer(design_space, evaluator,
                         workload_data["id"], seed, n_sim, agent),
        CFLLMBOOptimizer(design_space, evaluator, workload_data["id"], seed, n_sim,
                         agent, n_llm=n_llm),
    ]
    rows: list[dict] = []
    for optimizer in optimizers:
        print(f"\nMenjalankan metode {optimizer.method_name} | workload={workload_data['id']} "
              f"| seed={seed} | N_sim={n_sim}")
        history = optimizer.run()
        if len(history) != n_sim:
            raise RuntimeError(
                f"Budget evaluasi tidak terpenuhi: {len(history)} != {n_sim}")
        valid_count = sum(bool(row["valid_flag"]) for row in history)
        print(f"Selesai: {len(history)} evaluasi, {valid_count} valid "
              f"({100.0*valid_count/len(history):.1f}%).")
        rows.extend(history)
    return rows


def sanity_check(args: argparse.Namespace) -> int:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    rows = run_experiment(
        "workload_resnet50_conv2d.yaml",
        42,
        15,
        4,
        args.backend,
        args.llm_provider,
        gp_n_init=5,
    )
    output = RESULT_DIR / "sanity_check_log.csv"
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(output, index=False)
    frame = pd.read_csv(output)
    expected = 4 * 15
    if len(frame) != expected or list(frame.columns) != CSV_COLUMNS:
        raise RuntimeError(
            "Sanity check gagal: jumlah baris/schema CSV tidak sesuai")
    print(f"\nSanity check berhasil: {len(frame)} evaluasi tercatat.")
    print(f"CSV: {output.relative_to(ROOT)}")
    print(summarize_results(frame).to_string(index=False))
    return 0


def full_benchmark(args: argparse.Namespace) -> int:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for workload in ("workload_resnet50_conv2d.yaml", "workload_bert_matmul.yaml"):
        for seed in (42, 123, 2026):
            rows.extend(
                run_experiment(
                    workload,
                    seed,
                    60,
                    20,
                    args.backend,
                    args.llm_provider,
                    gp_n_init=10,
                )
            )
    output = RESULT_DIR / "master_benchmark_log.csv"
    frame = pd.DataFrame(rows, columns=CSV_COLUMNS)
    frame.to_csv(output, index=False)
    if len(frame) != 4 * 2 * 3 * 60:
        raise RuntimeError(
            "Full benchmark tidak menghasilkan tepat 1.440 evaluasi")
    print(f"\nFull benchmark selesai: {len(frame)} evaluasi.")
    print(f"CSV: {output.relative_to(ROOT)}")
    print(summarize_results(frame).to_string(index=False))
    try:
        plots = generate_figures(frame, RESULT_DIR)
        for path in plots:
            print(f"Plot: {path.relative_to(ROOT)}")
    except RuntimeError as exc:
        print(f"Pembuatan plot dilewati: {exc}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CF-LLM-BO Systolic Array DSE Framework")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--sanity-check",
        action="store_true",
        help="Jalankan 4 metode x 1 workload x 1 seed x 15 evaluasi"
    )
    mode.add_argument("--full-benchmark", action="store_true",
                      help="Jalankan 4 metode x 2 workload x 3 seed x 60 evaluasi")
    parser.add_argument("--backend", choices=("analytical",
                        "timeloop"), default="analytical")
    parser.add_argument("--llm-provider", choices=("heuristic_sim", "gemini", "openai"),
                        default="heuristic_sim")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return sanity_check(args) if args.sanity_check else full_benchmark(args)
    except (OSError, ValueError, KeyError, RuntimeError, ArithmeticError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
