# Final Project Pengolahan Sinyal Digital - Analisis PPG In-Ear (EarSet)

Kelompok: Arsa, Rayyan, Akhmad Farid, Kak Cello, Mitha · Dosen: Pak Asif Ali Zamzami
Universitas Airlangga - FTMM, Teknik Robotika dan Kecerdasan Buatan, UAS Ganjil 2026/2027

Analisis spektral DFT/FFT dan perancangan filter FIR–IIR untuk mereduksi *baseline drift* dan derau
pada sinyal PPG *in-ear*.

## Kasus
- **Paper:** A. Montanari, A. Ferlini, A. N. Balaji, C. Mascolo, F. Kawsar. *EarSet: A Multi-Modal Dataset
  for Studying the Impact of Head and Facial Movements on In-Ear PPG Signals.* Scientific Data 10:850 (2023).
  doi:10.1038/s41597-023-02762-3
- **Dataset:** A. Ferlini dkk. *EarSet: A Multi-Modal In-Ear Dataset* (versi 2). Zenodo, 2023.
  doi:10.5281/zenodo.8142332. File `EarSet_v1.zip` (±326 MB; ±994 MB setelah diekstrak),
  md5 `0a1996071d8a741ddccc5467c35ef34a`, lisensi CC BY 4.0. **Dataset tidak disertakan di repo ini** —
  unduh dari Zenodo.
- **Sinyal:** hanya data *earbud* (arahan bimbingan 15 Des 2026): PPG hijau telinga kiri (MAXM86161,
  ADC 19-bit, fs = 100 Hz) dan akselerometer LSM6DSRX di ear-tip yang sama sebagai penanda gerakan.
  Data sabuk dada Zephyr di dataset tidak dipakai.
- **Inti analisis:** sinyal PPG saat diam dan saat berjalan di-DFT (implementasi sendiri, N = 1024 sesuai
  brief) dan ditumpuk dalam satu grafik. Saat diam hanya ada puncak detak jantung; saat berjalan puncak
  jantung dan puncak gerakan menyatu pada N = 1024 (Δf = 0,098 Hz) dan baru terpisah dengan FFT N = 2048
  di Bagian 3.4 (1,42 Hz jantung, 1,51 Hz langkah, dibuktikan dengan spektrum akselerometer).

## Struktur folder
```
.
├── README.md
├── requirements.txt
├── gambar/                 grafik yang dipakai di laporan (Gambar 1–9, 300 dpi)
├── Dataset/                 <- (tidak di-commit) hasil ekstrak EarSet_v1.zip: P0..P29, README, Demographics.csv
└── kode/
    ├── config.py            pengaturan bersama (peserta, blok, spesifikasi filter)
    ├── earset_io.py         pembaca data + koreksi masalah data
    ├── psd_lib.py           DFT, window, desain & implementasi FIR/IIR — dikoding sendiri
    ├── bagian1_akuisisi.py  Bagian 1: karakterisasi akuisisi
    ├── bagian2_dft.py       Bagian 2: DFT dari definisi
    ├── bagian3_fft.py       Bagian 3: FFT, waktu komputasi, window, zero-padding, pita
    ├── bagian4_filter.py    Bagian 4: spesifikasi, FIR, IIR, perbandingan, paper
    ├── jalankan_semua.py    menjalankan Bagian 1–4 berurutan
    └── output/              (dibuat otomatis) grafik .png, tabel .csv, log_hasil.txt
```
Lokasi dataset dapat diubah dengan variabel lingkungan `EARSET_DIR`.

## Kebutuhan
Python ≥ 3.10, `numpy`, `pandas`, `matplotlib` (`scipy` **tidak** diperlukan).
```
pip install -r requirements.txt
```

## Cara menjalankan
```
cd kode
python jalankan_semua.py          # semua bagian, ±1,5–2 menit (Bagian 4 memproses semua peserta)
python bagian2_dft.py             # atau per bagian
```
Peserta studi kasus dapat diganti: `set PESERTA=P11` (Windows) / `PESERTA=P11 python ...` (Linux/Mac).
Grafik tersimpan di `kode/output/bagianX/` (dengan judul) dan `kode/output/laporan/` (tanpa judul, 300 dpi).
Teks hasil tersimpan di `kode/output/log_hasil.txt`.

## Pemetaan ke instruksi proyek
| Instruksi | Skrip / fungsi | Keluaran |
|---|---|---|
| 1.1 Ringkasan sistem akuisisi | `bagian1_akuisisi.py` | `ringkasan_akuisisi.csv` |
| 1.2 Nyquist & resolusi fs/N | idem | `nyquist_resolusi.csv` |
| 1.3 Kecukupan fs & anti-aliasing | idem (lebar pita 99%/99,9% daya) | `lebar_pita_per_peserta.csv` |
| 1.4 Plot domain waktu + masalah | idem | `gambar1_4_domain_waktu.png` |
| 2.1 DFT dari definisi | `psd_lib.dft()` (dua loop, tanpa FFT) | — |
| 2.2–2.3 Segmen N=1024 (maks. brief), diam vs berjalan dalam satu grafik, magnitudo & fasa | `bagian2_dft.py` | `gambar2_dft_diam_vs_gerak.png` |
| 2.4 Komponen dominan (jantung, gerakan, baseline) | idem (`tafsir_puncak`) | `komponen_dominan.csv` |
| 3.1 Verifikasi FFT vs DFT | `bagian3_fft.verifikasi()` | `gambar3_1_verifikasi.png` |
| 3.2 Waktu komputasi vs O(N²), O(N log N) | `waktu_komputasi()` | `gambar3_2_waktu_komputasi.png` |
| 3.3 Window rect/Hann/Hamming | `perbandingan_window()` | `gambar3_3_window.png`, `sifat_window.csv` |
| 3.4 Zero-padding (dua nada + PPG berjalan: N=1024 vs N=2048) | `zero_padding()` | `gambar3_4_zero_padding.png` |
| 3.5 Pita sinyal vs pita gangguan | `spektrum_penuh()` | `gambar3_5_spektrum_penuh.png`, `ringkasan_pita.csv` |
| 3.6 Banding dengan paper | idem (pita HR, spectral kurtosis) | log |
| 4.1 Spesifikasi filter | `bagian4_filter.cetak_spesifikasi()` | `spesifikasi_filter.csv` |
| 4.2 FIR (window Kaiser) | `psd_lib.desain_fir_kaiser()`, `konvolusi_fir()` | `gambar4_1`, `gambar4_2`, `gambar4_3` |
| 4.3 IIR (Butterworth bilinear) & banding FIR | `psd_lib.desain_iir_butter()`, `filter_sos()`, `filtfilt_sos()` | `gambar4_1..4_3`, `dua_puncak_filter.csv`, `redaman_ringkas.csv`, `beban_komputasi.csv` |
| 4.4 Tanpa fungsi filter pustaka | semua di `psd_lib.py` | — |
| 4.5 Banding dengan filter paper | replika Butterworth orde 4, 0,4–4 Hz | `verifikasi_respons.csv`, `gambar4_1` |

## Gambar laporan
Folder `gambar/` berisi grafik yang dipakai di laporan (dibuat ulang oleh skrip ke `kode/output/laporan/`).

| No. | Isi | File |
|---|---|---|
| 1 | Sinyal PPG mentah P2 saat diam, berjalan, berlari (poin 1.4) | [`gambar1_4_domain_waktu.png`](gambar/gambar1_4_domain_waktu.png) |
| 2 | DFT sendiri, diam vs berjalan dalam satu grafik (poin 2.2–2.4) | [`gambar2_dft_diam_vs_gerak.png`](gambar/gambar2_dft_diam_vs_gerak.png) |
| 3 | Waktu komputasi DFT vs FFT (poin 3.2) | [`gambar3_2_waktu_komputasi.png`](gambar/gambar3_2_waktu_komputasi.png) |
| 4 | Window rectangular, Hann, Hamming (poin 3.3) | [`gambar3_3_window.png`](gambar/gambar3_3_window.png) |
| 5 | Efek zero-padding (poin 3.4) | [`gambar3_4_zero_padding.png`](gambar/gambar3_4_zero_padding.png) |
| 6 | Spektrum penuh PPG vs akselerometer (poin 3.5) | [`gambar3_5_spektrum_penuh.png`](gambar/gambar3_5_spektrum_penuh.png) |
| 7 | Respons magnitudo, fasa, delay grup FIR/IIR/replika paper (poin 4.2–4.3) | [`gambar4_1_respons_frekuensi.png`](gambar/gambar4_1_respons_frekuensi.png) |
| 8 | Respons impuls FIR/IIR dan diagram kutub-nol IIR (poin 4.3) | [`gambar4_2_impuls_kutub_nol.png`](gambar/gambar4_2_impuls_kutub_nol.png) |
| 9 | Hasil filter pada PPG P2, domain waktu dan frekuensi (poin 4.3) | [`gambar4_3_hasil_sinyal.png`](gambar/gambar4_3_hasil_sinyal.png) |

## Pemakaian pustaka (sesuai ketentuan H)
- **Bagian 2 & 4:** DFT, window, desain filter, konvolusi FIR, persamaan beda IIR, dan filter maju-mundur
  ditulis sendiri di `psd_lib.py`. Tidak ada `numpy.fft` atau `scipy.signal` di file tersebut.
- **Bagian 4** tidak memakai fungsi pustaka DSP sama sekali: spektrum untuk analisis hasil dihitung dengan
  DFT buatan sendiri `psd_lib.dft_satu_sisi()` (rumus DFT ditulis sebagai perkalian matriks; hasilnya
  sama dengan FFT hingga galat relatif ~1e-15).
- **Bagian 1 & 3:** `numpy.fft` dipakai (diizinkan brief).
- NumPy dipakai di semua bagian hanya sebagai alat hitung array (penjumlahan, `exp`, `cos`, dll.).

## Penanganan data (temuan saat pengecekan, tidak tertulis di dokumentasi dataset)
1. Awal tiap file IMU berisi ±30 sampel sisa rekaman sebelumnya (timestamp melompat mundur) → dibuang.
2. Setelan LED berganti tiap 30 s (lompatan DC) → sinyal diolah per blok 30 s; studi kasus memakai
   blok setelan ke-4 (sama dengan yang dianalisis paper).

## Pernyataan penggunaan AI
*(wajib diisi kelompok sesuai ketentuan H — sebutkan alat AI yang dipakai dan untuk bagian apa)*
