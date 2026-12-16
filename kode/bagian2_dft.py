"""
BAGIAN 2 — DFT (implementasi sendiri, tanpa FFT)
  2.1 Fungsi DFT langsung dari definisi -> psd_lib.dft()
  2.2 Diterapkan pada segmen N = 1024 sampel (10,24 s), sesuai brief (N maksimum 1024).
      Δf = fs/N = 0,098 Hz. Saat berjalan, puncak jantung dan puncak gerakan hanya berjarak
      ±0,1 Hz sehingga pada N = 1024 keduanya masih menyatu; pemisahannya ditunjukkan di
      Bagian 3.4 dengan FFT N = 2048 (FFT tidak dibatasi N).
  2.3 Plot spektrum magnitudo dan fasa, sumbu frekuensi dalam Hz
  2.4 Identifikasi komponen dominan dan kaitkan dengan fenomena fisik
Segmen: peserta C.PESERTA, blok setelan LED ke-4, mulai 5 s setelah awal blok.
Sesuai bimbingan: sinyal diam dan bergerak (C.AKT_GERAK) di-DFT dan ditumpuk dalam satu grafik;
label puncak "gerakan" ditentukan dari DFT akselerometer earbud yang sama (tanpa Zephyr).
"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config as C
import earset_io as io
import psd_lib as L

B = "bagian2"
N = 1024           # brief Bagian 2.2: N maksimum 1024
MULAI = 5.0          # detik setelah awal blok


def segmen(akt):
    d = io.muat(C.PESERTA, akt, C.SISI, C.KANAL)
    t, x, a = io.ambil_blok(d, C.BLOK)
    i0 = int(MULAI * io.FS)
    return t[i0:i0 + N], x[i0:i0 + N], a[:, i0:i0 + N]


def puncak_lokal(mag, f, fmin, fmax, n_maks=8, rel=0.3):
    """Puncak lokal di [fmin, fmax]; disaring relatif terhadap puncak terbesar di pita yang sama."""
    idx = [k for k in range(1, len(mag) - 1)
           if fmin <= f[k] <= fmax and mag[k] > mag[k - 1] and mag[k] >= mag[k + 1]]
    if not idx:
        return []
    idx = [k for k in idx if mag[k] >= rel * max(mag[i] for i in idx)]
    return sorted(idx, key=lambda k: -mag[k])[:n_maks]


def spektrum_satu_sisi(x):
    """DFT buatan sendiri -> (f, amplitudo satu sisi, fasa); DC dibuang dulu."""
    x0 = np.asarray(x, float) - np.mean(x)
    n = len(x0)
    X = L.dft(x0)
    half = n // 2 + 1
    mag = np.abs(X[:half]) / n
    mag[1:-1] *= 2
    return L.sumbu_frekuensi(n, io.FS)[:half], mag, np.angle(X[:half])


def frek_gerak(acc, fmin=0.5, fmax=4.0):
    """Frekuensi gerak dominan dari |akselerometer| (DFT buatan sendiri)."""
    am = np.sqrt((acc ** 2).sum(0))
    f, A, _ = spektrum_satu_sisi(am)
    m = (f >= fmin) & (f <= fmax)
    return f[m][np.argmax(A[m])], f, A


def tafsir_puncak(f, mag, f_gerak, df, fmin=0.5, fmax=4.0):
    """Beri label tiap puncak 0,05–10 Hz memakai data earbud saja:
    - puncak yang frekuensinya = kelipatan frekuensi gerak IMU (±1,5Δf) -> gerakan
    - puncak terbesar lain di 0,5–4 Hz -> detak jantung; kelipatannya -> harmonik
    - < 0,5 Hz -> baseline drift / respirasi."""
    idx = puncak_lokal(mag, f, 0.01, 0.5, n_maks=1) + puncak_lokal(mag, f, 0.5, 10, n_maks=6)
    label = {}
    if f_gerak is not None:
        for k in idx:
            for h in (1, 2, 3):
                if abs(f[k] - h * f_gerak) <= 1.5 * df:
                    label[k] = "gerakan (frekuensi langkah, cocok IMU)" if h == 1 else f"harmonik ke-{h} gerakan"
    calon = [k for k in idx if k not in label and fmin <= f[k] <= fmax]
    f_hr = f[max(calon, key=lambda k: mag[k])] if calon else np.nan
    for k in idx:
        if k in label:
            continue
        if f[k] < fmin:
            label[k] = "baseline drift / respirasi"
            continue
        for h in (1, 2, 3, 4):
            if abs(f[k] - h * f_hr) <= 1.5 * df:
                label[k] = "detak jantung" if h == 1 else f"harmonik ke-{h} detak jantung"
                break
        else:
            label[k] = "lainnya (derau)"
    return idx, label, f_hr


def main():
    print("=" * 78 + "\nBAGIAN 2 — DFT (dari definisi, tanpa FFT)\n" + "=" * 78)
    fs = io.FS
    df = fs / N
    print(f"Segmen N = {N} sampel = {N / fs:.2f} s, resolusi Δf = fs/N = {df:.4f} Hz ({df * 60:.2f} bpm)")
    print("Sesuai bimbingan: hanya data earbud (PPG + IMU ear-tip); sinyal diam dan bergerak di-DFT lalu ditumpuk.")

    # 2.1 Uji kebenaran DFT: x[n] = cos(2π k0 n/N) -> |X[k]| = N/2 di k0 dan N−k0, nol di bin lain
    k0 = 13
    Xu = np.abs(L.dft(np.cos(2 * np.pi * k0 * np.arange(N) / N)))
    sisa = np.delete(Xu, [k0, N - k0]).max()
    print(f"Uji cosinus (N = {N}, k0 = {k0}, f0 = {k0 * fs / N:.3f} Hz): |X[{k0}]| = {Xu[k0]:.1f}, "
          f"|X[{N - k0}]| = {Xu[N - k0]:.1f} (teori N/2 = {N / 2:.0f}); maks bin lain = {sisa:.1e}")

    hasil, semua = {}, []
    for akt in ["still", C.AKT_GERAK]:
        t, x, a = segmen(akt)
        t0 = time.perf_counter()
        f, mag, fasa = spektrum_satu_sisi(x)
        dur = time.perf_counter() - t0
        fg, fa, A = frek_gerak(a)
        f_gerak = fg if akt != "still" else None
        idx, label, f_hr = tafsir_puncak(f, mag, f_gerak, df)
        menyatu = f_gerak is not None and abs(f_hr - f_gerak) <= 2 * df
        if menyatu:     # Δf = 0,098 Hz ≈ jarak jantung–gerakan: keduanya jatuh di satu punuk
            for k in idx:
                if label[k] == "detak jantung":
                    label[k] = "jantung + gerakan menyatu (Δf terlalu kasar)"
        hasil[akt] = dict(f=f, mag=mag, fasa=fasa, fa=fa, A=A, idx=idx, label=label, f_hr=f_hr, f_gerak=f_gerak)
        print(f"\n[{akt}] waktu DFT = {dur:.2f} s | " + (f"punuk gabungan jantung+gerakan, puncak di {f_hr:.3f} Hz" if menyatu
              else f"puncak detak jantung = {f_hr:.3f} Hz ({60 * f_hr:.0f} bpm)")
              + (f" | frekuensi gerak IMU = {f_gerak:.3f} Hz ({60 * f_gerak:.0f} langkah/menit)" if f_gerak else ""))
        for k in idx:
            semua.append(dict(aktivitas=akt, f_Hz=round(f[k], 4), f_per_menit=round(f[k] * 60, 1),
                              amplitudo=round(mag[k], 2), fasa_rad=round(fasa[k], 3), tafsiran=label[k]))

    nama = {"still": "diam (tanpa aktivitas)", C.AKT_GERAK: "berjalan (aktivitas)"}
    gaya = {"still": dict(color="C0", ls="-"), C.AKT_GERAK: dict(color="C1", ls="--")}
    geser = {("still", "detak jantung"): (-6, 14, "right"), (C.AKT_GERAK, "detak jantung"): (0, 6, "center"),
             (C.AKT_GERAK, "gerakan"): (5, 0, "left"), (C.AKT_GERAK, "menyatu"): (6, 4, "left")}
    catatan = []
    fig, ax = plt.subplots(3, 1, figsize=(12, 11), gridspec_kw=dict(height_ratios=[1.5, 1, 0.8]))
    for akt, h in hasil.items():
        z = h["f"] <= 6
        ax[0].plot(h["f"][z], h["mag"][z], lw=1.2, marker=".", ms=3, label=nama[akt], **gaya[akt])
        ax[1].plot(h["fa"][z], h["A"][z], lw=1.1, **gaya[akt])
        kuat = z & (h["mag"] >= 0.05 * h["mag"][z].max())
        ax[2].plot(h["f"][kuat], h["fasa"][kuat], "o" if akt == "still" else "s", ms=3, color=gaya[akt]["color"])
        for k in h["idx"]:
            lb = h["label"][k]
            jenis = "detak jantung" if lb == "detak jantung" else (
                "menyatu" if lb.startswith("jantung + gerakan") else ("gerakan" if lb.startswith("gerakan") else None))
            if jenis and h["f"][k] <= 6:
                dx, dy, ha = geser[(akt, jenis)]
                teks = {"detak jantung": "jantung", "gerakan": "gerakan", "menyatu": "jantung + gerakan"}[jenis] \
                    + f" {h['f'][k]:.2f} Hz".replace(".", ",")
                catatan.append((teks, h["f"][k], h["mag"][k], gaya[akt]["color"]))
    g = hasil[C.AKT_GERAK]["f_gerak"]
    for a_ in ax[:2]:
        a_.axvline(g, color="C1", ls=":", lw=1)
    ax[0].axvspan(0, 0.5, color="red", alpha=0.06)
    ytop = 1.35 * max(h["mag"][(h["f"] >= 0.5) & (h["f"] <= 6)].max() for h in hasil.values())
    ax[0].set_ylim(0, ytop)
    for i, (teks, fx, my, warna) in enumerate(sorted(catatan, key=lambda c: -c[2])):   # label di area kosong kanan
        ax[0].annotate(teks, (fx, my), xytext=(1.9, (0.85 - 0.17 * i) * ytop), textcoords="data", ha="left",
                       va="center", fontsize=8, color=warna,
                       arrowprops=dict(arrowstyle="-", color=warna, lw=0.6, shrinkA=2, shrinkB=3))
    ax[0].set(title=f"{C.PESERTA}: amplitudo PPG A[k] = 2|X[k]|/N, diam vs berjalan (DFT sendiri; < 0,5 Hz drift, terpotong)",
              xlabel="frekuensi (Hz)", ylabel="amplitudo (count)", xlim=(0, 6))
    ax[1].set(title="Amplitudo akselerometer ear-tip (penanda frekuensi gerak)",
              xlabel="frekuensi (Hz)", ylabel="amplitudo (milli-g)", xlim=(0, 6))
    ax[2].set(title="Fasa ∠X[k] pada bin dengan amplitudo ≥ 5% maksimum", xlabel="frekuensi (Hz)", ylabel="fasa (rad)",
              xlim=(0, 6), ylim=(-np.pi - 0.2, np.pi + 0.2))
    ax[0].legend(fontsize=8)
    fig.suptitle(f"Gambar 2 — DFT PPG diam vs bergerak, N = {N}, fs = {fs:.0f} Hz, Δf = {df:.3f} Hz", fontsize=10)
    C.simpan(fig, B, "gambar2_dft_diam_vs_gerak.png")

    tab = pd.DataFrame(semua)
    tab.to_csv(f"{C.out_dir(B)}/komponen_dominan.csv", index=False)
    print("\n[2.4] Komponen dominan (puncak baseline < 0,5 Hz + puncak lokal 0,5–10 Hz ≥ 30% puncak terbesar):")
    print(tab.to_string(index=False))
    np.save(f"{C.out_dir(B)}/segmen_still.npy", segmen("still")[1])     # dipakai Bagian 3


if __name__ == "__main__":
    main()
