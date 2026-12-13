# CLAUDE.md — CF-LLM-BO (mengikuti PRD v2.0)

## Wajib di awal setiap sesi
1. Baca `docs/PRD.md` (sumber kebenaran) dan `docs/PROGRESS.md`.
2. Sebutkan: versi PRD, peran pengguna (Orang 1 atau Orang 2), tugas berikutnya.
3. Jika file tidak bisa kamu baca, minta ditempelkan. Jangan menebak isinya.

## Aturan
- Jangan mengubah keputusan PRD. Jika menurutmu salah, jelaskan dan berhenti; tunggu persetujuan dua orang.
- Hanya edit file milik peran ini (PRD §12).
- Jangan mengklaim kode sudah jalan atau tes lulus tanpa output perintahnya.
- Jangan mengarang angka, hasil, referensi, atau format output Timeloop.
- Tulis tes dulu untuk perilaku baru. Jangan melemahkan tes agar lulus.
- Python 3.11+, type hints, `numpy.random.default_rng(seed)`, UTF-8.
- API key hanya lewat environment variable. Jangan commit key, `__pycache__`, atau log besar.
- Dependency baru harus disebutkan alasannya.

## Akhir setiap sesi
Tambahkan ke `docs/PROGRESS.md` (tambah di bawah, jangan menimpa):

    ## <tanggal> — Orang <1/2> — PRD v2.0
    Selesai:
    Bukti (perintah + ringkasan output):
    Belum selesai / masalah:
    Langkah berikutnya:
    Perlu keputusan bersama:
