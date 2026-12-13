# Gerbang Timeloop (PRD §6.1)

**Status: BELUM DIUJI** (bukan LULUS, bukan GAGAL). Di sesi cloud 13 Des 2026,
`docker pull` ditolak oleh pengaturan jaringan (HTTP 403 untuk registry-1.docker.io).
Belum ada template Timeloop yang ditulis atau dijalankan.

## Menjalankan di mesin sendiri
Sumber: https://github.com/Accelergy-Project/accelergy-timeloop-infrastructure

    git clone https://github.com/Accelergy-Project/accelergy-timeloop-infrastructure
    cd accelergy-timeloop-infrastructure
    # isi USER_UID dan USER_GID di docker-compose.yaml
    DOCKER_ARCH=amd64 docker-compose pull        # Apple Silicon: arm64
    DOCKER_ARCH=amd64 docker-compose run infrastructure
    docker images --digests                      # catat tag dan digest

Jalankan contoh resmi dulu, catat versi, baru buat template.

## Rencana pemetaan 11 parameter (BELUM diverifikasi terhadap Timeloop)
| Parameter | Rencana di Timeloop |
|---|---|
| TM1, TN1, TK1 | faktor loop temporal M, N, K di level L1 (RF) |
| TM2, TN2 | jumlah tile L1 per tile L2; dibagi antara loop spasial (ux, uy) dan temporal L2 |
| TK2 | faktor temporal K di level L2 |
| loop_order | permutasi loop di level L2 dan DRAM (periksa konvensi urutan dalam/luar) |
| PX, PY | ukuran mesh PE di arsitektur; batas faktor spasial M dan N |
| B_L1_bytes | kapasitas RF per PE |
| B_L2_kb | kapasitas SRAM global |

## Risiko yang harus dicek dulu
- analytical_v2 memakai `ceil(TM2/ux)`. Bila TM2 tidak habis dibagi ux, mapping Timeloop
  memerlukan faktor tak sempurna; dukungannya belum diperiksa.
- RF tiap PE menampung satu tile per tensor; perlakuan tensor C (4 byte) perlu dicocokkan
  dengan datawidth per data-space.

## Lima kriteria
| # | Kriteria | Hasil |
|---|---|---|
| 1 | Image resmi menjalankan contoh bawaan | belum diuji |
| 2 | 20 kandidat valid per workload tanpa error | belum diuji |
| 3 | Energi, cycle, area terbaca dari output | belum diuji |
| 4 | Input sama, output sama | belum diuji |
| 5 | loop_order mengubah jumlah akses | belum diuji |
