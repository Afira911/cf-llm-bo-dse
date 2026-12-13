# PROGRESS — CF-LLM-BO

## 2026-12-13 — Keputusan bersama — PRD v2.0
Selesai: tim menyetujui seluruh usulan PRD v2.0 (M ResNet 784, analytical_v2 sebagai cadangan setelah gerbang Timeloop Hari 3, rumus area baru, 5 metode, 10 seed, model awal gemini-3.5-flash).
Bukti: persetujuan tim.
Belum selesai / masalah: kode belum diubah; Timeloop dan API Gemini belum diuji; koefisien model masih asumsi.
Langkah berikutnya: T0 Orang 1 dan Orang 2 (kontrak EvalResult digabung ke main lebih dulu).
Perlu keputusan bersama: -

## 2026-12-13 — Orang 1 — PRD v2.0
Selesai: T0 (.gitignore, pycache dihapus dari git, kontrak diagnostics/backend), T1–T4, T6, T7 di branch `feat/evaluator`. ResNet M=784.
Bukti (perintah + ringkasan output):
- `pytest -q` awal: 15 lulus. Setelah perubahan: 60 lulus.
- `python runner.py --sanity-check` (di salinan repo): 60 evaluasi tercatat.
- `python scripts/sample_stats.py` (20.000 sampel, seed 42; `results/sample_stats.json`): valid ResNet 25,7%, BERT 15,9%. Batas latensi (dari yang valid) compute/SRAM/DRAM: ResNet 74/8/18%, BERT 67/11/23%.
- `python scripts/reference_optimum.py` (menyeluruh; `results/reference_optimum.json`): EDP optimum ResNet 3,8308e7, BERT 3,2835e9 µJ·cycles.
Belum selesai / masalah:
- Gerbang Timeloop (T5) BELUM DIUJI: registry Docker diblokir di sesi ini. Batas akhir Hari 3. Lihat `docs/timeloop_mapping.md`.
- Referensi optimum hanya berlaku bila backend akhirnya analytical_v2.
- Analisis baru diuji dengan CSV buatan dan CSV sanity 11 kolom; CSV pilot belum ada.
- `results/sanity_check_log.csv` di repo masih dari model lama.
- PRD.md ada di root, sedangkan CLAUDE.md menyebut `docs/PRD.md`.
Langkah berikutnya: Orang 1 menjalankan gerbang Timeloop di mesin dengan Docker; merge commit kontrak ke main.
Perlu keputusan bersama:
- FACTOR_DIVISIBILITY_ERROR: PRD tidak mendefinisikan excess_ratio. Dipakai 1,0 per dimensi gagal (di YAML), required=T1·T2, capacity=D.
- Kode itu hanya muncul di log bila config tak habis-bagi sampai ke evaluator. Bila agen menganggapnya "di luar domain" dan retry (PRD §8.1), kode tidak pernah terpicu, padahal gerbang pilot melarang kendala mustahil terpicu.
- Holm diterapkan per (workload, metrik) untuk best_edp, vmr_pct, repair_rate; uji best_edp memakai EDP mentah. Konfirmasi sebelum pilot.
Untuk Orang 2 (file miliknya, tidak diubah):
- runner.py: backend `analytical` kini alias `analytical_v2`; ganti namanya.
- CSV belum punya 14 kolom tambahan PRD §10; tanpa `is_repair` repair rate kosong, tanpa `backend` gap tidak bisa dihitung.
- optimizers.py: baseline penalti 8.0 bertentangan dengan PRD §8.2.
- llm_agent.py: masih fallback diam-diam dan default `gemini-2.0-flash` (PRD §8.1).
- DesignSpace kini punya `describe()`; `encode()` menghasilkan 16 fitur.

## 2026-12-13 (malam) — Orang 1 — PRD v2.0
Selesai:
- Kontrak data digabung ke `main` (fast-forward `1fbd72a..1d9461e`: .gitignore/pycache + `diagnostics`, `backend`).
- Disetujui Orang 1: (a) excess_ratio 1,0 per dimensi untuk FACTOR_DIVISIBILITY_ERROR; (b) retry vs evaluator mengikuti §8.1; (c) Holm per (workload, metrik).
- Penerapan (b), tanpa mengubah PRD: config tak habis-bagi dari LLM = di luar domain, retry 3× lalu `fallback_random` (tugas Orang 2). Pemeriksaan di evaluator tetap ada sebagai pengaman, sehingga kode itu wajar tidak muncul di log benchmark.
Bukti (perintah + ringkasan output):
- `pytest -q` pada commit 1d9461e: 16 lulus. `git push origin 1d9461e:refs/heads/main`: berhasil.
- `docker pull timeloopaccelergy/accelergy-timeloop-infrastructure:latest`: ditolak lagi (HTTP 403, registry-1.docker.io).
Belum selesai / masalah:
- Gerbang Timeloop tetap BELUM DIUJI; harus dijalankan di mesin lain sebelum 15 Desember.
- `main` hanya berisi kontrak: `diagnostics` masih kosong sampai `feat/evaluator` digabung.
Langkah berikutnya: jalankan `docs/timeloop_mapping.md` di mesin dengan Docker.
Perlu keputusan bersama:
- Persetujuan Orang 2 untuk (a)–(c) belum tercatat.
- §13 "tidak ada kendala yang mustahil terpicu": sepakati artinya (kalimatnya bisa dibaca dua arah).

## 2026-12-13 (22.39) — Orang 1 — PRD v2.0
Selesai: keputusan (a)–(c) di entri sebelumnya disetujui DUA orang (Orang 1 dan Orang 2), disampaikan oleh Orang 1.
Bukti (perintah + ringkasan output): pernyataan Orang 1 di sesi ini.
Belum selesai / masalah: gerbang Timeloop belum diuji; arti kalimat gerbang pilot §13 belum disepakati.
Langkah berikutnya: tidak berubah.
Perlu keputusan bersama: arti §13.
