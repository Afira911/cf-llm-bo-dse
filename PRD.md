# PRD.md
# Product Requirements Document: CF-LLM-BO DSE Framework

> **Status:** Terkunci (Fase 2 Selesai — Siap Eksekusi Tahap 2–5 Fast-Track Workflow)  
> **Judul Riset:** *Constraint-Feedback LLM-Assisted Bayesian Optimization (CF-LLM-BO) for Multi-Objective Data Tiling and Memory Hierarchy Design Space Exploration in Systolic-Array AI Accelerators*  
> **Basis Literatur:** 20 Jurnal Terbedah (`P01–P20` pada `ORSIKOM Literature Matrix`)

---

## 1. Ringkasan Eksekutif & Tujuan Produk

**CF-LLM-BO** adalah kerangka kerja eksperimen berbasis Python CLI untuk melakukan *Automated Design Space Exploration* (DSE) pada konfigurasi *data tiling* dan hierarki memori akselerator AI berbasis *Systolic Array* menggunakan simulator **Timeloop + Accelergy** (dilengkapi model analitik 3-level deterministik sebagai *fallback* lokal).

### Masalah yang Diselesaikan
1. **Cold-Start & Infeasible Mapping pada Bayesian Optimization (BO):** Ruang kombinasi *tiling* dan ukuran *buffer* bersifat diskrit dan dipenuhi batasan keras perangkat keras (*hardware mapping constraints*). Vanilla GP-BO membuang banyak anggaran evaluasi pada titik tidak valid atau memperlakukannya sekadar sebagai penalti numerik tanpa memahami akar penyebab kegagalan perangkat keras (`P02` MCT-Explorer, `P13` SENNA, `P18` MEDEA).
2. **Biaya Pra-Pelatihan Masif pada Model Generatif 2026:** Pendekatan generatif terbaru seperti `DiffAxE` (`P05`, 2026) membutuhkan ~46,7 juta sampel latih sehingga tidak praktis untuk skenario anggaran simulasi terbatas ($N_{\text{sim}}$ kecil).
3. **Kontribusi Utama (Novelty):** Mengusulkan **Constraint-Violation Feedback Loop** dua tahap (`CF-LLM-BO`):
   - **Tahap 1 ($t = 1 \dots N_{\text{LLM}}$):** Agen LLM menerima log pelanggaran spesifik dari evaluator (`L1_RF_OVERFLOW`, `L2_SRAM_OVERFLOW`, `PE_ARRAY_EXCEEDED`, `AREA_BUDGET_EXCEEDED`) untuk melakukan *warm-start* dan perbaikan iteratif (*constraint-aware repair*).
   - **Tahap 2 ($t = N_{\text{LLM}}+1 \dots N_{\text{sim}}$):** *Constrained Gaussian Process BO* (`GP-BO`) mengeksploitasi ruang desain dengan memaksimalkan *Constrained Expected Improvement* ($\text{CEI}(x) = \text{EI}(x) \times P(v(x)=1 \mid x)$) pada objektif terkendala $\log_{10}(\text{EDP}(x))$.

---

## 2. Target Pengguna & Lingkup Sistem

- **Pengguna Utama:** Tim peneliti riset arsitektur komputer (ORSIKOM) untuk eksperimen kuantitatif, studi ablasi, dan penyusunan artikel ilmiah IMRAD.
- **In-Scope (Diteliti):**
  - Arsitektur *Systolic Array* 3-level hierarki memori: `L1_RF` (*Register File* per PE), `L2_SRAM` (*Global Buffer*), dan `L3_DRAM` (LPDDR4) pada teknologi 32nm dengan batas luas area $A_{\max} = 5.0\text{ mm}^2$ dan batas PE $N_{\text{PE}} = 1024$.
  - Dua *workload* GEMM representatif: **ResNet-50 Conv2D** (`conv3_x`) dan **BERT-Base MatMul** (FFN).
  - Komparasi terkontrol 4 metode pada anggaran evaluasi seragam $N_{\text{sim}} = 60$ lintas 3 *random seed* (`42, 123, 2026`).
- **Out-of-Scope (Tidak Diteliti / Future Work):**
  - Sintesis RTL Verilog / gate-level, fabrikasi silikon, dan simulasi *full-system* `gem5`.
  - *Adaptive Handoff Scheduling* dinamis ($\Delta \text{HV}$) dan *Cross-Workload Transferability* (ditangguhkan ke *Future Work* demi ketajaman kausalitas eksperimen).

---

## 3. Spesifikasi Matematis & Formulasi DSE

### 3.1 Ruang Parameter Desain Diskrit ($\mathcal{X}$)
Setiap kandidat konfigurasi $x \in \mathcal{X}$ adalah vektor 11 dimensi:
$$x = (T_M^{(1)}, T_N^{(1)}, T_K^{(1)}, T_M^{(2)}, T_N^{(2)}, T_K^{(2)}, \pi_{\text{loop}}, P_X, P_Y, B_{\text{L1}}, B_{\text{L2}})$$

| Simbol | Field Python | Domain Nilai Valid | Keterangan |
| :--- | :--- | :--- | :--- |
| $T_M^{(1)}, T_N^{(1)}, T_K^{(1)}$ | `TM1, TN1, TK1` | Pembagi bilangan bulat dari $M, N, K$ | Faktor *tiling* temporal level `L1_RF` |
| $T_M^{(2)}, T_N^{(2)}, T_K^{(2)}$ | `TM2, TN2, TK2` | Pembagi sisa $M/T_M^{(1)}, N/T_N^{(1)}, K/T_K^{(1)}$ | Faktor *tiling* temporal level `L2_SRAM` |
| $\pi_{\text{loop}}$ | `loop_order` | `{"MNK","MKN","NMK","NKM","KMN","KNM"}` | Permutasi urutan *loop* (*dataflow stationarity*) |
| $(P_X, P_Y)$ | `PX, PY` | `{(8,8),(16,8),(16,16),(32,16),(32,32),(64,32)}` | Dimensi spasial *PE Array* |
| $B_{\text{L1}}$ | `B_L1_bytes` | `{64, 128, 256, 512, 1024, 2048}` (Byte) | Kapasitas *Register File* lokal per PE |
| $B_{\text{L2}}$ | `B_L2_kb` | `{32, 64, 128, 256, 512, 1024}` (KB) | Kapasitas *Global SRAM Buffer* on-chip |

### 3.2 Himpunan Konfigurasi Valid ($\Omega$) & Kode Pelanggaran ($\mathcal{E}$)
Konfigurasi $x$ dinyatakan valid ($v(x) = 1$) jika dan hanya jika memenuhi seluruh pertidaksamaan perangkat keras berikut (presisi: `Inputs=1B`, `Weights=1B`, `Outputs=4B`):
1. **Divisibility Constraint:** $M \bmod (T_M^{(1)} T_M^{(2)}) = 0$, $N \bmod (T_N^{(1)} T_N^{(2)}) = 0$, $K \bmod (T_K^{(1)} T_K^{(2)}) = 0$ $\rightarrow$ pelanggaran: `FACTOR_DIVISIBILITY_ERROR`.
2. **PE Array Constraint ($g_{\text{PE}}$):** $P_X \times P_Y \le 1024$ $\rightarrow$ pelanggaran: `PE_ARRAY_EXCEEDED`.
3. **L1 Register File Constraint ($g_{\text{L1}}$):** $(T_M^{(1)} T_K^{(1)} \cdot 1) + (T_K^{(1)} T_N^{(1)} \cdot 1) + (T_M^{(1)} T_N^{(1)} \cdot 4) \le B_{\text{L1}}$ $\rightarrow$ pelanggaran: `L1_RF_OVERFLOW`.
4. **L2 SRAM Buffer Constraint ($g_{\text{L2}}$):** $\frac{1}{1024}\left[(T_M^{(1)}T_M^{(2)}T_K^{(1)}T_K^{(2)} \cdot 1) + (T_K^{(1)}T_K^{(2)}T_N^{(1)}T_N^{(2)} \cdot 1) + (T_M^{(1)}T_M^{(2)}T_N^{(1)}T_N^{(2)} \cdot 4)\right] \le B_{\text{L2}}$ $\rightarrow$ pelanggaran: `L2_SRAM_OVERFLOW`.
5. **Chip Area Budget Constraint ($g_{\text{Area}}$):** $A(x) \le A_{\max} = 5.0\text{ mm}^2$ $\rightarrow$ pelanggaran: `AREA_BUDGET_EXCEEDED`.

### 3.3 Fungsi Objektif Terkendala & Surrogate Target
$$\min_{x \in \Omega} f(x) = \text{EDP}(x) = E(x) \times L(x)$$
Untuk melatih model *surrogate* Gaussian Process (GP), nilai target dinormalisasi dan diberi penalti terukur ($\lambda_{\text{pen}} = 1.5$):
$$\tilde{y}(x) = \begin{cases} \log_{10}(\text{EDP}(x)), & \text{jika } x \in \Omega \\ \max_{x' \in \mathcal{D}_{\text{valid}}} \log_{10}(\text{EDP}(x')) + \lambda_{\text{pen}} \cdot \sum_{k} \max(0, g_k(x)), & \text{jika } x \notin \Omega \end{cases}$$

---

## 4. Spesifikasi Workload & Protokol Eksperimen

### 4.1 Beban Kerja Uji (2 Workloads)
| ID Workload | File Konfigurasi | Dimensi GEMM $(M, N, K)$ | Representasi Layer |
| :--- | :--- | :--- | :--- |
| `resnet50_conv2d` | `configs/workload_resnet50_conv2d.yaml` | $M=3136, N=128, K=1152$ | ResNet-50 `conv3_x` ($56\times56$, $C_{\text{in}}=128$, $C_{\text{out}}=128$, $3\times3$) |
| `bert_matmul` | `configs/workload_bert_matmul.yaml` | $M=512, N=3072, K=768$ | BERT-Base Transformer FFN Linear Projection |

### 4.2 Empat Metode Pembanding Terkontrol
1. **`random`:** Pengambilan sampel acak konsisten-faktor sebanyak $N_{\text{sim}}$ iterasi.
2. **`vanilla_gp_bo`:** Inisialisasi acak ($n_{\text{init}}=10$) diikuti GP-BO (kernel Matern $\nu=2.5$ + WhiteKernel, akuisisi Expected Improvement standar) tanpa LLM dan tanpa *feasibility classifier*.
3. **`llm_only` (Uji Ablasi):** Agen LLM dengan *Constraint-Violation Feedback Loop* penuh selama $N_{\text{sim}}$ iterasi tanpa tahap GP-BO.
4. **`cf_llm_bo` (Metode Usulan):**
   - Iterasi $1 \dots N_{\text{LLM}}$ ($N_{\text{LLM}}=20$): Agen LLM mengusulkan kandidat menggunakan konteks *Top-5 Valid History* + *Last-5 Constraint Violation Logs*.
   - Iterasi $N_{\text{LLM}}+1 \dots N_{\text{sim}}$ ($N_{\text{BO}}=40$): GP-BO + `RandomForestClassifier` ($P(v=1 \mid x)$) memilih kandidat memaksimalkan $\text{CEI}(x) = \text{EI}(x) \times P(v=1 \mid x)$ dari *pool* 2.000 kandidat konsisten-faktor.

### 4.3 Mode Eksekusi CLI (`runner.py`)
- **Mode Sanity Check (`--sanity-check`):** 4 metode $\times$ 1 workload (`resnet50_conv2d`) $\times$ 1 seed (`42`) $\times$ $N_{\text{sim}}=10$ ($N_{\text{LLM}}=4$) $\rightarrow$ output `results/sanity_check_log.csv`.
- **Mode Full Benchmark (`--full-benchmark`):** 4 metode $\times$ 2 workloads $\times$ 3 seeds (`42, 123, 2026`) $\times$ $N_{\text{sim}}=60$ ($N_{\text{LLM}}=20$) = 24 run (1.440 evaluasi) $\rightarrow$ output `results/master_benchmark_log.csv`.

---

## 5. Metrik Evaluasi & Output Deliverables

1. **Valid Mapping Ratio (%):** $\frac{\sum_{t=1}^{N_{\text{sim}}} v(x_t)}{N_{\text{sim}}} \times 100\%$ (mengukur efektivitas *Constraint-Violation Feedback Loop*).
2. **Best EDP ($\mu\text{J} \cdot \text{cycles}$) & Kurva Konvergensi:** $\min_{t \le k, x_t \in \Omega} \text{EDP}(x_t)$ terhadap anggaran simulasi $k \in [1, 60]$ (rata-rata $\pm$ standar deviasi lintas 3 seed).
3. **Dekomposisi PPA Terpisah:** Melaporkan Energi ($E$ dalam $\mu\text{J}$), Latensi ($L$ dalam *cycles*), dan Area ($A$ dalam $\text{mm}^2$) pada konfigurasi terbaik tiap metode.
4. **Studi Kasus Log Perbaikan LLM:** Bukti kualitatif transisi konfigurasi sebelum dan sesudah menerima pesan error `L1_RF_OVERFLOW` / `L2_SRAM_OVERFLOW`.
