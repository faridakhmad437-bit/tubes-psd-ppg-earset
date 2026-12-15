"""
BAGIAN 1 — Karakterisasi Akuisisi Data
  1.1 Rangkum sistem akuisisi (sensor, pengondisi sinyal, ADC, fs, N)
  1.2 Hitung frekuensi Nyquist (fs/2) dan resolusi frekuensi (fs/N)
  1.3 Nilai kecukupan fs dan keberadaan filter anti-aliasing
  1.4 Plot sinyal domain waktu dan tandai masalah yang terlihat
Catatan: Bagian 1 boleh memakai fungsi pustaka; np.fft dipakai untuk estimasi lebar pita.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config as C
import earset_io as io

B = "bagian1"


def lebar_pita_daya(x, fs, persen=99.0):
    """Frekuensi di bawah mana `persen`% daya sinyal (tanpa DC) berada."""
    x = x - x.mean()
    P = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / fs)
    kum = np.cumsum(P) / P.sum()
    return f[np.searchsorted(kum, persen / 100)]


def main():
    print("=" * 78 + "\nBAGIAN 1 — KARAKTERISASI AKUISISI DATA\n" + "=" * 78)

    # ---------------- 1.1 Ringkasan sistem akuisisi (dari paper) ----------------
    ringkas = pd.DataFrame([
        ["Sensor PPG", "Maxim MAXM86161 (modul optik: LED hijau ~530 nm, merah 660 nm, IR 880 nm + fotodioda + AFE + ADC)"],
        ["Lokasi", "ear-tip di liang telinga kiri & kanan"],
        ["Pengondisi sinyal", "AFE terintegrasi MAXM86161; parameter yang diatur: arus LED & waktu integrasi (4 setelan, ganti tiap 30 s). "
                              "Paper tidak menyebut filter anti-aliasing / pengolahan analog lain"],
        ["ADC", "19 bit (nilai PPG adalah keluaran ADC, tanpa konversi satuan)"],
        ["fs (nominal)", "100 Hz untuk PPG dan IMU"],
        ["Sensor gerak", "ST LSM6DSRX (akselerometer + giroskop 3 sumbu), 100 Hz, co-located di ear-tip"],
        ["Acuan", "Zephyr Bioharness 3.0 (sabuk dada) — HR/BR 1 Hz, sudah diproses perangkat"],
        ["Durasi", "2 menit per aktivitas (4 blok × 30 s setelan LED); 30 peserta; ±17 jam total"],
    ], columns=["Komponen", "Keterangan (sumber: paper EarSet)"])
    print("\n[1.1] Sistem akuisisi menurut paper:")
    print(ringkas.to_string(index=False))
    ringkas.to_csv(f"{C.out_dir(B)}/ringkasan_akuisisi.csv", index=False)

    # ---------------- Ukuran dari data aktual ----------------
    d = io.muat(C.PESERTA, "still", C.SISI, C.KANAL)
    dt_ms = np.diff(d["t"]) * 1000
    fs_ukur = 1000 / np.median(dt_ms)
    print(f"\n[Data {C.PESERTA} still] Δt median = {np.median(dt_ms):.2f} ms (fs terukur {fs_ukur:.2f} Hz), "
          f"Δt min/maks = {dt_ms.min():.0f}/{dt_ms.max():.0f} ms, std = {dt_ms.std():.2f} ms")
    print(f"  Penanda setelan LED di file: {d['penanda']}  (blok pertama tidak bertanda)")
    N_total = len(d["ppg"])
    N_blok = [int((d["cfg"] == c).sum()) for c in np.unique(d["cfg"])]
    print(f"  N per rekaman = {N_total} sampel ({N_total / io.FS:.1f} s); N per blok setelan = {N_blok}")

    # ---------------- 1.2 Nyquist & resolusi ----------------
    fs = io.FS
    print(f"\n[1.2] Frekuensi Nyquist = fs/2 = {fs / 2:.1f} Hz")
    tabel_res = pd.DataFrame([
        ["Rekaman penuh (2 menit)", N_total, fs / N_total],
        ["Satu blok setelan LED (±30 s)", N_blok[C.BLOK], fs / N_blok[C.BLOK]],
        ["Segmen DFT Bagian 2", 1024, fs / 1024],
    ], columns=["Data", "N", "Resolusi fs/N (Hz)"])
    tabel_res["Resolusi (bpm)"] = tabel_res["Resolusi fs/N (Hz)"] * 60
    print(tabel_res.round(4).to_string(index=False))
    tabel_res.to_csv(f"{C.out_dir(B)}/nyquist_resolusi.csv", index=False)

    # ---------------- 1.3 Kecukupan fs & anti-aliasing ----------------
    print("\n[1.3] Lebar pita sinyal (99% daya, blok setelan 4, DC dibuang) per peserta & aktivitas:")
    rows = []
    for pid in io.daftar_peserta():
        for akt in C.AKT_UTAMA:
            if not io.ada(pid, akt):
                continue
            dd = io.muat(pid, akt)
            _, x, _ = io.ambil_blok(dd, C.BLOK)
            P = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)))) ** 2
            f = np.fft.rfftfreq(len(x), 1 / fs)
            rows.append(dict(peserta=pid, aktivitas=akt, bw99_Hz=lebar_pita_daya(x, fs, 99),
                             bw999_Hz=lebar_pita_daya(x, fs, 99.9),
                             daya_20_50Hz_persen=100 * P[f >= 20].sum() / P.sum(),
                             imu_sampel_dibuang=dd["imu_dibuang"]))
    t13 = pd.DataFrame(rows)
    t13.to_csv(f"{C.out_dir(B)}/lebar_pita_per_peserta.csv", index=False)
    print(t13.groupby("aktivitas")[["bw99_Hz", "bw999_Hz", "daya_20_50Hz_persen"]]
          .describe().loc[:, (slice(None), ["mean", "max"])].round(2).to_string())
    print(f"  -> 99,9% daya PPG berada di bawah {t13.bw999_Hz.max():.1f} Hz (maksimum semua rekaman); "
          f"Nyquist {fs/2:.0f} Hz, jadi fs = 100 Hz memadai (oversampling ≥ {fs/2/t13.bw999_Hz.max():.1f}× terhadap pita 99,9%).")
    print("  -> Anti-aliasing: paper tidak menyebut filter anti-aliasing. Daya di 20–50 Hz rata-rata "
          f"{t13.daya_20_50Hz_persen.mean():.4f}% (maks {t13.daya_20_50Hz_persen.max():.4f}%) -> lantai derau datar, tanpa puncak teralias yang jelas.")
    print("     Kedipan lampu 100 Hz (listrik 50 Hz) akan teralias tepat ke 0 Hz pada fs = 100 Hz,")
    print("     dan 50 Hz jatuh tepat di Nyquist -> perlu dibahas dengan merujuk datasheet MAXM86161 (fitur ambient light cancellation).")
    print(f"  Sampel IMU sisa rekaman sebelumnya yang dibuang: rata-rata {t13.imu_sampel_dibuang.mean():.0f} sampel/file")

    # ---------------- 1.4 Plot domain waktu ----------------
    fig, ax = plt.subplots(3, 3, figsize=(15, 9))
    for j, akt in enumerate(C.AKT_UTAMA):
        dd = io.muat(C.PESERTA, akt)
        t = dd["t"] - dd["t"][0]
        ax[0, j].plot(t, dd["ppg"], lw=0.4)
        for c in range(1, dd["cfg"].max() + 1):
            tc = t[np.argmax(dd["cfg"] == c)]
            ax[0, j].axvline(tc, color="r", ls="--", lw=0.8)
        ax[0, j].annotate("lompatan DC akibat\nganti setelan LED", xy=(t[np.argmax(dd["cfg"] == 1)], np.median(dd["ppg"])),
                          xytext=(25, -45), textcoords="offset points", color="r", fontsize=8,
                          arrowprops=dict(arrowstyle="->", color="r"))
        ax[0, j].set(title=f"{C.PESERTA} {akt}: PPG hijau raw, 2 menit", xlabel="waktu (s)", ylabel="nilai ADC (count)")
        tb, x, a = io.ambil_blok(dd, C.BLOK)
        tb = tb - dd["t"][0]
        m = (tb >= tb[0] + 5) & (tb < tb[0] + 15)
        ax[1, j].plot(tb[m], x[m], lw=0.8)
        tr = np.polyval(np.polyfit(tb[m], x[m], 3), tb[m])
        ax[1, j].plot(tb[m], tr, "r--", lw=1.2, label="tren lambat (baseline drift)")
        ax[1, j].set(title=f"Zoom 10 s (blok setelan 4)", xlabel="waktu (s)", ylabel="nilai ADC (count)")
        ax[1, j].legend(fontsize=7, loc="upper right")
        amag = np.sqrt((a ** 2).sum(0))
        ax[2, j].plot(tb[m], amag[m], lw=0.8, color="C2")
        ax[2, j].set(title="|akselerometer| ear-tip (sumber motion artifact)", xlabel="waktu (s)", ylabel="percepatan (milli-g)")
    fig.suptitle("Gambar 1.4 — Sinyal domain waktu. Masalah yang tampak: lompatan DC tiap 30 s (setelan LED), "
                 "baseline drift lambat, dan distorsi pulsa saat bergerak (motion artifact)", fontsize=10)
    C.simpan(fig, B, "gambar1_4_domain_waktu.png")


if __name__ == "__main__":
    main()
