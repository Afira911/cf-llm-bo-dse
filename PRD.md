# PRD v2.0 — CF-LLM-BO

Status: **berlaku** sejak 13 Desember 2026. Menggantikan PRD lama.
Jika dokumen, kode, atau chat AI bertentangan, **PRD ini yang menang**.
Perubahan hanya boleh dengan persetujuan Orang 1 dan Orang 2, naikkan versi, dan catat di §14.

Judul: *Constraint-Feedback LLM-Assisted Bayesian Optimization for EDP-Oriented Data Tiling and Memory Hierarchy Design Space Exploration in Systolic-Array AI Accelerators*

## 1. Tujuan dan pertanyaan riset
- RQ1: Apakah diagnosis pelanggaran terstruktur menaikkan *repair rate* dan *valid mapping ratio* dibanding LLM tanpa diagnosis?
- RQ2: Apakah CF-LLM-BO menemukan EDP valid yang lebih rendah daripada pembanding pada anggaran 60 evaluasi?

Hipotesis **boleh gagal**. Hasil dilaporkan apa adanya. Dilarang menyetel metode setelah melihat hasil full benchmark.

## 2. Lingkup
Masuk: satu GEMM per workload, hierarki RF (L1) → SRAM (L2) → DRAM, tiling dua level, urutan loop, ukuran PE mesh, kapasitas buffer.
Keluar: RTL, gem5, multi-objektif/hypervolume, handoff adaptif, transferabilitas, multi-layer.

## 3. Workload
| id | M | N | K | Keterangan |
|---|---|---|---|---|
| resnet50_conv2d | 784 | 128 | 1152 | conv3_x, output 28×28, 3×3×128 → 128, sebagai GEMM (im2col) |
| bert_matmul | 512 | 3072 | 768 | FFN BERT-Base, sequence 512 |

Keterbatasan wajib ditulis di paper: representasi im2col tidak memodelkan reuse sliding window.

## 4. Ruang desain
x = (TM1,TN1,TK1, TM2,TN2,TK2, loop_order, PX,PY, B_L1_bytes, B_L2_kb) → **11 parameter**
- T*1: ukuran tile L1. T*2: **jumlah** tile L1 per tile L2. Ukuran tile L2 = T*1 × T*2.
- TM1·TM2 membagi M; TN1·TN2 membagi N; TK1·TK2 membagi K.
- loop_order: MNK, MKN, NMK, NKM, KMN, KNM (luar → dalam), dipakai di level L2 dan DRAM.
- (PX,PY): (8,8), (16,8), (16,16), (32,16), (32,32), (64,32)
- B_L1_bytes (per PE): 64, 128, 256, 512, 1024, 2048
- B_L2_kb: 32, 64, 128, 256, 512, 1024

## 5. Kendala (presisi: input 1 B, weight 1 B, output 4 B)
| Kode | Valid jika |
|---|---|
| L1_RF_OVERFLOW | TM1·TK1 + TK1·TN1 + 4·TM1·TN1 ≤ B_L1 |
| L2_SRAM_OVERFLOW | (TM·TK + TK·TN + 4·TM·TN)/1024 ≤ B_L2, dengan TM=TM1·TM2 dst. |
| PE_ARRAY_EXCEEDED | PX·PY ≤ 1024 |
| AREA_BUDGET_EXCEEDED | A(x) ≤ 5,0 mm² |
| FACTOR_DIVISIBILITY_ERROR | aturan pembagi di §4 |

A(x) = 1,15 × [P·0,0008 + P·(B_L1/1024)·0,004 + B_L2·0,002], P = PX·PY.

**Pemeriksa kendala Python adalah satu-satunya penentu validitas**, sama untuk semua backend. Timeloop hanya menghitung PPA untuk kandidat valid. Jika Timeloop menolak kandidat yang lolos, catat TIMELOOP_MAPPING_REJECTED; bila > 1% evaluasi, model kendala wajib diperbaiki.

## 6. Backend
Satu benchmark = satu backend. Dilarang mencampur.

### 6.1 Gerbang Timeloop (batas: akhir Hari 3)
Pakai Timeloop bila SEMUA terpenuhi:
1. Docker image resmi menjalankan contoh bawaan.
2. Adapter mengevaluasi 20 kandidat valid per workload tanpa error.
3. Energi, cycle, dan area terbaca dari output.
4. Input sama → output sama.
5. Mengubah loop_order mengubah jumlah akses pada minimal satu kasus.
Jika gagal: pakai `analytical_v2`, dan naskah **wajib** menyebutnya model analitik, bukan Timeloop.

### 6.2 analytical_v2
Jumlah tile: DRAM n_d = D/(T_d1·T_d2). Spasial: ux = min(PX,TM2), uy = min(PY,TN2). SRAM: c_M = ceil(TM2/ux), c_N = ceil(TN2/uy), c_K = TK2.

Faktor muat ulang tensor X dengan dimensi tak relevan r: f_X = count_r bila ada loop di dalam r (menurut loop_order) dengan count > 1; selain itu 1. A=(M,K), B=(K,N), C=(M,N).

- DRAM_bytes = M·K·f_A(n) + K·N·f_B(n) + 4·M·N·(2·f_C(n) − 1)
- SRAM_bytes = n_M·n_N·n_K × [TM·TK·f_A(c) + TK·TN·f_B(c) + 4·TM·TN·(2·f_C(c) − 1)]
- MACs = M·N·K (bukan 2MNK)
- E_pJ = 80·DRAM_bytes + 8·sqrt(B_L2/256)·SRAM_bytes + 0,15·sqrt(B_L1/512)·10·MACs + 0,8·MACs
- compute = n_M·n_N·n_K · c_M·c_N·c_K · TM1·TN1·TK1
- latency = max(compute, SRAM_bytes/128, DRAM_bytes/16)
- E_uJ = E_pJ/1e6; EDP = E_uJ × latency (µJ·cycles)

Semua koefisien ada di YAML. Ini **asumsi model**, bukan data silikon. Sebelum submit, cari sumbernya (mis. tabel Accelergy/CACTI) atau nyatakan sebagai asumsi.

## 7. Kontrak data
DesignConfig: tidak berubah dari v1.
EvalResult: valid, error_reason (tag dipisah "|"), energy_uJ, latency_cycles, area_mm2, edp, violation_severity, **diagnostics: list[dict]**, **backend: str**.

Diagnostic:
```json
{"code":"L1_RF_OVERFLOW","level":"L1_RF","tensor":"C",
 "required":640,"capacity":256,"unit":"B","excess_ratio":1.5,
 "breakdown":{"A":64,"B":64,"C":512}}
```
tensor = penyumbang terbesar (null untuk PE dan AREA). excess_ratio = required/capacity − 1. violation_severity = jumlah excess_ratio.

DesignSpace: sample(rng), candidates(n,seed), contains(cfg), encode(cfgs) → (n,16), describe() → dict domain.
Encoder: 6 fitur log2(T)/log2(D) (0 bila D=1), 6 one-hot loop_order, 4 fitur log2 min-max (PX, PY, B_L1, B_L2).

## 8. Metode (5)
| id | Isi |
|---|---|
| random | acak, factor-consistent |
| vanilla_gp_bo | 10 acak + 50 GP-EI |
| llm_only | 60 evaluasi LLM dengan diagnosis |
| llm_bo_nofb | 20 LLM **tanpa diagnosis** + 40 constrained GP-BO |
| cf_llm_bo | 20 LLM dengan diagnosis + 40 constrained GP-BO |

Tanpa duplikat dalam satu run. Setiap evaluasi (valid atau tidak) memakai 1 anggaran.

### 8.1 Protokol LLM
- Provider gemini, model awal `gemini-3.5-flash`, temperature 0,7. Cek halaman deprecation sebelum pilot; setelah pilot model **dikunci**.
- Prompt berisi: dimensi, semua rumus §5, domain §4, tujuan EDP, top-5 valid, 5 kandidat invalid terakhir, daftar config yang sudah dicoba, skema JSON.
- cf_llm_bo / llm_only: kandidat invalid disertai diagnostics.
- llm_bo_nofb: kandidat invalid hanya ditandai "invalid". **Ini satu-satunya perbedaan.**
- Mode REPAIR bila evaluasi t−1 invalid (parent_iter = t−1, minta perbaiki config itu); selain itu EXPLORE.
- API/jaringan gagal: retry 3× lalu **hentikan run** (bisa dilanjutkan). Dilarang fallback diam-diam.
- JSON rusak, di luar domain, atau duplikat: retry 3× dengan pesan kesalahan, lalu sampel acak bertanda `fallback_random`. Run dengan fallback > 5% diulang.
- Semua prompt, respons, token, retry disimpan di `results/llm_logs/*.jsonl`.
- `heuristic_sim` hanya untuk tes; hasilnya dilarang masuk paper.
- API key hanya dari environment variable.

### 8.2 GP-BO
- GP Matern 2,5 + WhiteKernel, normalize_y=True. Pool 2.000 unseen. EI dengan ξ=0,01.
- Target valid: log10(EDP). Invalid: y_worst + 1,5·(0,1 + log10(1 + severity)), y_worst = log10 EDP valid terburuk.
- Belum ada titik valid: pilih acak (jangan pakai angka 8,0).
- cf_llm_bo dan llm_bo_nofb: akuisisi EI × P(valid), RandomForest (100 pohon, min_samples_leaf=2, balanced). Satu kelas saja: P=1 untuk semua.
- vanilla_gp_bo: EI saja, target sama.

## 9. Eksperimen
- Seeds: 42, 123, 2026, 7, 11, 101, 202, 303, 404, 505
- Full: 5 metode × 2 workload × 10 seed = **100 run × 60 = 6.000 evaluasi**
- Pilot: 5 metode × 2 workload × seed 42, 123 = 20 run
- Sanity: 5 metode × ResNet × seed 42 × 15 evaluasi (3 LLM/init untuk metode dua tahap dan vanilla 5 init)
- Perkiraan panggilan LLM full: ±2.000 (di luar retry). Cek biaya dan rate limit setelah pilot.

## 10. Log CSV
Kolom 1–11 tetap: method, workload, seed, iter, x_config, valid_flag, error_reason, energy_uJ, latency_cycles, area_mm2, edp
Tambahan berurutan: backend, stage, candidate_source, is_repair, parent_iter, violation_severity, diagnostics_json, surrogate_trained, predicted_log_edp, predicted_p_valid, llm_model, prompt_tokens, completion_tokens, llm_retries
candidate_source: random | llm | gp | fallback_random. stage: init | llm | bo | random.

## 11. Metrik dan statistik
- VMR (%) = valid/60
- Best valid EDP (median, IQR)
- Repair rate = repair yang valid / seluruh repair attempt
- Iterasi sampai valid pertama
- Kurva best-so-far log10(EDP), **terpisah per workload**
- Gap ke referensi = best / EDP optimum referensi (hanya analytical_v2, dari pencarian menyeluruh)
- Wilcoxon signed-rank berpasangan per seed, per workload, koreksi Holm; bandingkan cf_llm_bo dengan 4 metode lain (llm_bo_nofb adalah uji utama RQ1)

## 12. Kepemilikan file
| Orang 1 (A) | Orang 2 (B + C) |
|---|---|
| configs/, src/design_space.py, src/timeloop_wrapper.py, src/analysis.py, scripts/reference_optimum.py, tests/test_design_space.py, tests/test_evaluator.py, tests/test_analysis.py | src/llm_agent.py, src/optimizers.py, runner.py, tests/test_llm_agent.py, tests/test_optimizers.py, requirements.txt |
Branch: `feat/evaluator` dan `feat/agent-experiment`. Jangan edit file milik orang lain; ajukan lewat issue/PR.

## 13. Jadwal
Hari 1 kontrak data (bersama) · Hari 2–4 implementasi · Hari 3 gerbang Timeloop · Hari 5 integrasi · Hari 6 pilot + review · Hari 7+ full benchmark.
Gerbang pilot: tes lulus, 0 fallback diam-diam, log lengkap, tidak ada kendala yang mustahil terpicu. EDP cf_llm_bo yang kalah **bukan** alasan mengubah evaluator.

## 14. Sinkronisasi naskah dan riwayat
Yang harus diubah di Bab 1–3: rasio 20/40; 11 parameter; kode error §5; rumus kendala, A_max, λ; 5 metode; 10 seed; 6.000 evaluasi; backend sesuai hasil gerbang; diagnosis berasal dari pemeriksa kendala (bukan "diekstrak dari log Timeloop", kecuali benar-benar diimplementasikan); rumus penalti §8.2; hapus "Multi-Objective", "Fast-Track", dan klaim "konvergensi terjamin".

| Versi | Tanggal | Perubahan |
|---|---|---|
| 2.0 | 2026-12-13 | Workload ResNet, analytical_v2, diagnosis terstruktur, ablasi tanpa feedback, protokol LLM, 10 seed |
