# CLAUDE.md
# CF-LLM-BO: Constraint-Feedback LLM-Assisted Bayesian Optimization for Systolic-Array DSE

> Dokumen ini adalah aturan utama untuk AI coding assistant. Baca sebelum membuat atau mengubah file. `PRD.md` adalah sumber kebutuhan produk dan kontrak teknis; `ORSIKOM Literature Matrix` adalah sumber posisi riset dan status progres.

## What this project does

CF-LLM-BO adalah framework eksperimen berbasis Python CLI untuk melakukan *Design Space Exploration* (DSE) otomatis pada konfigurasi *data tiling* dan hierarki memori akselerator AI berbasis *Systolic Array* menggunakan simulator Timeloop + Accelergy (dengan *fallback* model analitik 3-level yang menegakkan batasan identik).

Proyek ini dibuat untuk riset akademik arsitektur komputer guna mengevaluasi efisiensi sampel (*sample efficiency*) dan rasio konfigurasi valid (*Valid Mapping Ratio*) dalam meminimalkan *Energy-Delay Product* (EDP) di bawah anggaran simulasi terbatas ($N_{\text{sim}} = 60$).

Alur utamanya: memuat spesifikasi arsitektur dan *workload* YAML, membangkitkan kandidat konfigurasi diskrit yang konsisten terhadap faktor pembagi dimensi $(M, N, K)$, mengevaluasi kelayakan perangkat keras dan metrik PPA, mengekstrak pesan pelanggaran batasan (`L1_RF_OVERFLOW`, `L2_SRAM_OVERFLOW`, `PE_ARRAY_EXCEEDED`, `AREA_BUDGET_EXCEEDED`) ke dalam *Constraint-Violation Feedback Loop* LLM pada fase *warm-start*, lalu melanjutkan eksploitasi dengan *Constrained GP-BO* dan menyimpan seluruh log eksperimen ke CSV.

## AI-assisted file generation workflow

AI menghasilkan file kode, konfigurasi YAML, dan skrip analisis sesuai struktur proyek. Hasilnya diperiksa dan dijalankan melalui Visual Studio Code di direktori `D:\3_VSCODE\cf-llm-bo-dse`.

Aturan kerja:
1. Jangan menganggap file sudah berada di komputer lokal hanya karena AI telah menghasilkan isi file.
2. Saat diminta menghasilkan kode, sebutkan path relatif lengkap untuk setiap file, misalnya `src/timeloop_wrapper.py`.
3. Buat file secara bertahap sesuai *dependency* (`configs/` -> `src/design_space.py` -> `src/timeloop_wrapper.py` -> `src/llm_agent.py` -> `src/optimizers.py` -> `runner.py` -> `tests/`); jangan mengubah kontrak antar-modul tanpa memperbarui `PRD.md`.
4. Jangan mengarang bahwa file telah dibuat, dijalankan, atau lolos tes di VS Code sebelum diverifikasi pengguna.
5. Sertakan instruksi penempatan file dan perintah eksekusi/verifikasi yang relevan.
6. Setelah file dipindahkan ke *local workspace*, verifikasi dengan `python runner.py --sanity-check` dan `pytest`.
7. Jangan membuat file tambahan di luar struktur yang disepakati tanpa alasan dan persetujuan.

## Tech stack

| Area | Standard |
|---|---|
| Language | Python 3.11+ |
| IDE / local test | Visual Studio Code (`D:\3_VSCODE\cf-llm-bo-dse`) |
| Interface | Console / CLI (`argparse`) |
| Simulator Backend | Timeloop v0.4 + Accelergy CLI (`timeloop-model`) dengan fallback Analytical 3-Level Model |
| Surrogate Model | `scikit-learn` (`GaussianProcessRegressor` Matern $\nu=2.5$ + `WhiteKernel`) |
| Feasibility Classifier | `scikit-learn` (`RandomForestClassifier`) |
| Acquisition Function | Analytical Expected Improvement (`scipy.stats.norm`) $\times P(v=1 \mid x)$ |
| LLM Providers | Gemini API (`GEMINI_API_KEY`), OpenAI API (`OPENAI_API_KEY`), & offline `heuristic_sim` fallback |
| Config Format | YAML (`PyYAML`) |
| Data & Output | `pandas` / `csv` standar (`results/*.csv`) |
| Testing | `pytest` |
| Encoding | UTF-8 |
| Version control | Git |

Do not introduce heavy deep-learning frameworks (PyTorch/BoTorch/TensorFlow), web frameworks, databases, or external orchestration wrappers unless explicitly approved. Keep dependencies lean (`numpy`, `scipy`, `scikit-learn`, `PyYAML`, `pandas`, `pytest`).

## Architecture at a glance

Use a small modular architecture:

- `configs/`: YAML definitions for Systolic Array architecture (`arch_systolic_array.yaml`) and GEMM workloads (`workload_resnet50_conv2d.yaml`, `workload_bert_matmul.yaml`).
- `src/design_space.py`: `DesignConfig` dataclass, divisor utilities, discrete design space $\mathcal{X}$, factor-consistency validator, and normalized feature encoder for GP.
- `src/timeloop_wrapper.py`: `EvalResult` dataclass, `TimeloopEvaluator` (hardware constraint checker $g_k(x) \le 0$, structured error parser, Timeloop subprocess runner, and 3-level analytical fallback).
- `src/llm_agent.py`: `ConstraintFeedbackLLMAgent` (structured prompt builder with Top-5 valid history + Last-5 violation logs, Gemini/OpenAI HTTP client, JSON parser, and offline constraint-repair fallback).
- `src/optimizers.py`: `BaseOptimizer` and the 4 controlled methods (`RandomSearchOptimizer`, `VanillaGPBOOptimizer`, `LLMOnlyOptimizer`, `CFLLMBOOptimizer`).
- `src/analysis.py`: Statistical aggregation (mean $\pm$ std across 3 seeds), convergence curves, Valid Mapping Ratio summary, and matplotlib figure generator (Tahap 4).
- `runner.py`: Single CLI entry point supporting `--sanity-check` and `--full-benchmark`.
- `results/`: Output directory for `sanity_check_log.csv`, `master_benchmark_log.csv`, and publication plots.
- `tests/`: Unit tests verifying divisor constraints, overflow diagnostics, surrogate penalty math, and optimizer determinism.

The four optimization methods remain isolated classes inheriting from `BaseOptimizer`. Shared domain configs and constraint checks must not be duplicated.

### Source of truth and logs

`TimeloopEvaluator` is the sole authority for hardware constraint validation and PPA metrics (`energy_uJ`, `latency_cycles`, `area_mm2`, `edp`).
- Every single simulator evaluation (whether valid or invalid) must be recorded in `BaseOptimizer.history` and exported to CSV.
- Never silently drop invalid configurations from the log; `Valid Mapping Ratio` depends on recording all $N_{\text{sim}}$ attempts.
- Derived surrogate targets $\tilde{y}(x)$ must be recomputed cleanly from `history` at each GP-BO iteration using the current valid set $\mathcal{D}_{\text{valid}}$.

## Shared data contract

Use consistent field names across `DesignConfig`, `EvalResult`, JSON LLM outputs, and CSV exports.

`DesignConfig` must contain these exact attributes and types:

| Attribute | Python type | Rule |
|---|---|---|
| `TM1` | `int` | `> 0`, divisor of `M` |
| `TN1` | `int` | `> 0`, divisor of `N` |
| `TK1` | `int` | `> 0`, divisor of `K` |
| `TM2` | `int` | `> 0`, divisor of `M // TM1` |
| `TN2` | `int` | `> 0`, divisor of `N // TN1` |
| `TK2` | `int` | `> 0`, divisor of `K // TK1` |
| `loop_order` | `str` | One of `{"MNK", "MKN", "NMK", "NKM", "KMN", "KNM"}` |
| `PX` | `int` | `> 0`, spatial PE mesh X |
| `PY` | `int` | `> 0`, spatial PE mesh Y |
| `B_L1_bytes` | `int` | `> 0`, L1 Register File capacity per PE in bytes |
| `B_L2_kb` | `int` | `> 0`, L2 Global SRAM Buffer capacity in KB |

`EvalResult` must contain these exact attributes and types:
- `valid: bool`
- `error_reason: str` (empty string `""` if valid; pipe-delimited diagnostic tags if invalid)
- `energy_uJ: Optional[float]` (`None` when `valid == False`)
- `latency_cycles: Optional[float]` (`None` when `valid == False`)
- `area_mm2: float` (always finite and `> 0`, computed even when constraints fail)
- `edp: Optional[float]` (`energy_uJ * latency_cycles` when valid; `None` when invalid)
- `violation_severity: float` (`0.0` when valid; `> 0.0` proportional sum of relative constraint violations)

Master CSV (`results/master_benchmark_log.csv`) must preserve these exact 11 columns in order:
`method,workload,seed,iter,x_config,valid_flag,error_reason,energy_uJ,latency_cycles,area_mm2,edp`

## Conventions

### Python style

- Python 3.11+, UTF-8, type hints (`typing` / built-in generics) on all public functions and class methods.
- `snake_case` for functions, methods, variables, and module filenames; `PascalCase` for classes and dataclasses; `UPPER_SNAKE_CASE` for module constants.
- Four spaces for indentation; max line length 110 characters.
- Use `@dataclass` for structured data contracts (`DesignConfig`, `EvalResult`).
- Validate numeric outputs with `math.isfinite()` before logging or computing $\log_{10}(\text{EDP})$.
- Use `numpy.random.default_rng(seed)` for isolated per-run randomness; never rely on global `np.random.seed()`.

### Error handling and CLI

- User-facing CLI status messages and LLM prompts are in Indonesian (matching `PRD.md`), while code identifiers, CSV headers, and diagnostic error tags (`L1_RF_OVERFLOW`, etc.) remain in canonical English tokens.
- Malformed JSON or out-of-range values returned by an external LLM API must never crash an optimization run; catch parsing/network errors cleanly, log or fall back to constraint-repair sampling, and preserve the exact $N_{\text{sim}}$ evaluation budget.
- Never silently swallow unexpected bugs in core math or file I/O.
- Keep CLI argument parsing in `runner.py` separate from optimization logic in `src/`.

### Constraint-Violation Feedback Loop requirements

- Diagnostic error tags must explicitly identify the violated hardware resource so the LLM can reason about repairs:
  - `FACTOR_DIVISIBILITY_ERROR`
  - `PE_ARRAY_EXCEEDED`
  - `L1_RF_OVERFLOW`
  - `L2_SRAM_OVERFLOW`
  - `AREA_BUDGET_EXCEEDED`
- `feedback_buffer` must store `(config_dict, error_reason)` for failed evaluations and pass only the most recent 5 violations (`recent_violations[-5:]`) alongside the `top_valid_history` (`k=5`) into `build_structured_prompt()`.
- In `CFLLMBOOptimizer`, Stage 1 (`1 .. N_LLM`) uses LLM + Constraint-Violation Feedback Loop; Stage 2 (`N_LLM + 1 .. N_sim`) freezes LLM calls and uses `Constrained GP-BO` (`EI * P(v=1|x)`).

### Data integrity and state transitions

- Every run must execute strictly `N_sim` evaluations (`iter` from `1` to `N_sim`), regardless of how many evaluations are valid or invalid.
- In `CFLLMBOOptimizer`, if `n_sim < 20` (e.g., `--sanity-check` with `n_sim=10`), scale `n_llm` proportionally (`min(n_llm, max(3, n_sim // 3))`) so both Stage 1 and Stage 2 are exercised during sanity checks.
- Precision assumptions (`Inputs: 1` byte, `Weights: 1` byte, `Outputs: 4` bytes) and area budget (`5.0` mm^2) must remain identical across all 4 methods and both evaluator backends (Timeloop CLI and analytical fallback).

## Algorithm correctness rules

- **Divisor Consistency:** `TM1 * TM2` must divide `M`; `TN1 * TN2` must divide `N`; `TK1 * TK2` must divide `K`. Candidate pools for GP-BO must be sampled strictly from divisor-consistent configurations.
- **L1 & L2 Footprint Calculation:** Include all three tensors (`Inputs`, `Weights`, `Outputs`) multiplied by their respective byte precisions (`1, 1, 4`).
- **Penalized Surrogate Target $\tilde{y}(x)$:** Valid points use $\log_{10}(\text{EDP}(x))$; invalid points use $\max_{x' \in \mathcal{D}_{\text{valid}}} \log_{10}(\text{EDP}(x')) + 1.5 \cdot \max(0.1, \text{violation\_severity})$ (defaulting baseline worst valid to `8.0` if no valid point exists yet).
- **Constrained Expected Improvement (CEI):** Compute standard analytical $\text{EI}(x)$ against `y_best` (minimum valid $\log_{10}(\text{EDP})$), multiply element-wise by `RandomForestClassifier.predict_proba(X_pool)[:, 1]`, and select `argmax`. Handle single-class `v_obs` safely without crashing `predict_proba`.
- **Ablation Isolation:** `llm_only` must use the exact same `ConstraintFeedbackLLMAgent` as `cf_llm_bo` so performance gains in Stage 2 can be attributed cleanly to Constrained GP-BO exploitation.

## Avoid

- Changing the 11 CSV column names or order in `runner.py`.
- Dropping invalid evaluations from `history` (which artificially inflates `Valid Mapping Ratio` to 100%).
- Using multi-objective 3D Hypervolume (`EHVI`) or dynamic $\Delta\text{HV}$ handoff in the core pipeline (explicitly deferred to Future Work in `PRD.md`).
- Hardcoding API keys inside source files or YAML configs (always read from `os.getenv("GEMINI_API_KEY")` or `os.getenv("OPENAI_API_KEY")`).
- Mixing plotting/matplotlib code inside `src/optimizers.py` or `src/timeloop_wrapper.py`.
- Architectural drift: do not alter `DesignConfig`, `EvalResult`, or workload dimensions without updating `PRD.md` first.

## Collaboration and integration

- All team members and analysis scripts consume `results/master_benchmark_log.csv` using the frozen 11-column schema in `PRD.md`.
- Workload definitions in `configs/workload_resnet50_conv2d.yaml` and `configs/workload_bert_matmul.yaml` are the single source of truth for $(M, N, K)$ dimensions.
- Before pushing code changes or generating final paper figures, verify with `python runner.py --sanity-check` and `pytest`.

## Definition of done

A feature or pipeline stage is complete only when it adheres to `CLAUDE.md` and `PRD.md`, executes all 4 methods across the required seeds without crashing, produces valid CSV logs matching the 11-column contract, and passes `python runner.py --sanity-check` and `pytest`.
