"""
BAGIAN 3 — FFT (fungsi pustaka np.fft diizinkan)
  3.1 Verifikasi FFT vs DFT sendiri pada segmen yang sama -> galat maksimum
  3.2 Waktu komputasi DFT vs FFT untuk N = 256..4096, dibandingkan O(N²) & O(N log N)
  3.3 Perbandingan window rectangular, Hann, Hamming (kebocoran & main lobe)
  3.4 Efek zero-padding (memperhalus tampilan, tidak menambah resolusi)
  3.5 Spektrum sinyal penuh -> pita sinyal yang diinginkan vs pita gangguan
  3.6 Perbandingan dengan paper
"""
import time
import timeit
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config as C
import earset_io as io
import psd_lib as L
from bagian2_dft import segmen, N as N_SEG

B = "bagian3"
FS = io.FS
WINDOWS = {"Rectangular": L.jendela_rect, "Hann": L.jendela_hann, "Hamming": L.jendela_hamming}


def db(x, ref=None):
    x = np.abs(x)
    return 20 * np.log10(x / (ref if ref is not None else x.max()) + 1e-15)


# ---------------------------------------------------------------- 3.1
def verifikasi():
    _, x, _ = segmen("still")
    x = x - x.mean()
    Xd = L.dft(x)
    Xf = np.fft.fft(x)
    e = np.abs(Xd - Xf)
    print(f"\n[3.1] Segmen yang sama dengan Bagian 2 (N = {len(x)}):")
    print(f"  galat maks |X_DFT - X_FFT| = {e.max():.3e}   (|X| maks = {np.abs(Xf).max():.3e}, "
          f"galat relatif maks = {e.max() / np.abs(Xf).max():.3e})")
    print(f"  galat maks fasa (bin |X| ≥ 1% maks) = "
          f"{np.max(np.abs(np.angle(Xd / Xf))[np.abs(Xf) >= 0.01 * np.abs(Xf).max()]):.3e} rad")
    f = np.arange(len(x)) * FS / len(x)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    h = len(x) // 2
    ax[0].plot(f[:h], np.abs(Xd[:h]), lw=2, label="DFT sendiri")
    ax[0].plot(f[:h], np.abs(Xf[:h]), "--", lw=1, label="np.fft.fft")
    ax[0].set(xlim=(0, 6), title="Magnitudo DFT vs FFT (segmen Bagian 2)", xlabel="frekuensi (Hz)", ylabel="|X[k]| (count)")
    ax[0].legend()
    ax[1].semilogy(f[:h], e[:h] + 1e-16)
    ax[1].set(title="Galat absolut |X_DFT − X_FFT| per bin", xlabel="frekuensi (Hz)", ylabel="galat (count)")
    fig.suptitle("Gambar 3.1 — Verifikasi DFT sendiri terhadap FFT pustaka", fontsize=10)
    C.simpan(fig, B, "gambar3_1_verifikasi.png")
    return e.max()


# ---------------------------------------------------------------- 3.2
def waktu_komputasi():
    d = io.muat(C.PESERTA, "still")
    sinyal = d["ppg"] - d["ppg"].mean()
    Ns = [256, 512, 1024, 2048, 4096]
    rows = []
    for n in Ns:
        x = sinyal[:n]
        t0 = time.perf_counter(); L.dft(x); t_dft = time.perf_counter() - t0
        ulang = 2000
        t_fft = min(timeit.repeat(lambda: np.fft.fft(x), number=ulang, repeat=5)) / ulang
        rows.append(dict(N=n, t_DFT_s=t_dft, t_FFT_s=t_fft, rasio=t_dft / t_fft))
        print(f"  N = {n:5d}: DFT {t_dft:9.4f} s | FFT {t_fft * 1e6:8.2f} µs | DFT/FFT = {t_dft / t_fft:,.0f}×")
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{C.out_dir(B)}/waktu_komputasi.csv", index=False)
    n = tab.N.values.astype(float)
    c2 = tab.t_DFT_s.values[-1] / n[-1] ** 2
    c1 = tab.t_FFT_s.values[-1] / (n[-1] * np.log2(n[-1]))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(n, tab.t_DFT_s, "o-", label="DFT sendiri (terukur)")
    ax.loglog(n, c2 * n ** 2, "k--", lw=1, label="acuan O(N²)")
    ax.loglog(n, tab.t_FFT_s, "s-", label="np.fft.fft (terukur)")
    ax.loglog(n, c1 * n * np.log2(n), "k:", lw=1, label="acuan O(N log₂N)")
    fig.suptitle("Gambar 3.2 — Waktu komputasi DFT vs FFT", fontsize=10)
    ax.set(xlabel="panjang data N (sampel)", ylabel="waktu (s)")
    ax.set_xticks(Ns, [str(v) for v in Ns])
    ax.legend()
    C.simpan(fig, B, "gambar3_2_waktu_komputasi.png")
    kem_dft = np.polyfit(np.log(n), np.log(tab.t_DFT_s), 1)[0]
    kem_fft = np.polyfit(np.log(n), np.log(tab.t_FFT_s), 1)[0]
    print(f"  kemiringan log-log: DFT = {kem_dft:.2f} (teori 2), FFT = {kem_fft:.2f} (teori ≈1,0–1,1 untuk N log N;")
    print("  pada N kecil waktu FFT didominasi overhead pemanggilan fungsi, sehingga kemiringan terukur < 1)")
    return tab


# ---------------------------------------------------------------- 3.3
def sifat_window(nama, Nw=64, nfft=65536):
    w = WINDOWS[nama](Nw)
    W = np.abs(np.fft.fft(w, nfft))
    W_db = db(W)
    h = nfft // 2
    k = np.arange(h) * Nw / nfft               # sumbu dalam satuan bin (k = f·N/fs)
    i_null = next(i for i in range(1, h - 1) if W[i] < W[i - 1] and W[i] <= W[i + 1])
    lebar_null = 2 * k[i_null]                 # lebar main lobe null-ke-null (bin)
    i3 = np.argmax(W_db[:h] < -3)
    lebar_3db = 2 * k[i3]
    sidelobe = W_db[i_null:h].max()
    return dict(window=nama, main_lobe_null_bin=round(lebar_null, 2), main_lobe_3dB_bin=round(lebar_3db, 2),
                sidelobe_puncak_dB=round(sidelobe, 1)), k, W_db[:h]


def perbandingan_window():
    print("\n[3.3] Sifat window (N = 64, diukur dari spektrum window dengan zero-padding besar):")
    rows, kurva = [], {}
    for nm in WINDOWS:
        r, k, W = sifat_window(nm)
        rows.append(r); kurva[nm] = (k, W)
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False))
    tab.to_csv(f"{C.out_dir(B)}/sifat_window.csv", index=False)

    fig, ax = plt.subplots(2, 2, figsize=(15, 9))
    for nm, (k, W) in kurva.items():
        ax[0, 0].plot(k, W, lw=1, label=nm)
    ax[0, 0].set(xlim=(0, 10), ylim=(-100, 3), title="Spektrum window",
                 xlabel="offset frekuensi (bin = fs/N)", ylabel="magnitudo (dB)")
    ax[0, 0].legend()
    for i, akt in enumerate(["still", "walking"]):
        _, x, _ = segmen(akt)
        x = x - x.mean()
        f = np.fft.rfftfreq(len(x), 1 / FS)
        a = ax[0, 1] if i == 0 else ax[1, 0]
        for nm, wf in WINDOWS.items():
            X = np.fft.rfft(x * wf(len(x)))
            a.plot(f, db(X), lw=0.9, label=nm)
        a.set(xlim=(0, 10), ylim=(-80, 3), title=f"PPG {'diam' if akt == 'still' else 'berjalan'}, N = {len(x)}",
              xlabel="frekuensi (Hz)", ylabel="magnitudo relatif (dB)")
        a.legend(fontsize=8)
    # kebocoran: 2 nada berdekatan dengan amplitudo berbeda 40 dB
    n = np.arange(N_SEG)
    uji = np.sin(2 * np.pi * 1.25 * n / FS) + 0.01 * np.sin(2 * np.pi * 2.0 * n / FS)
    f = np.fft.rfftfreq(N_SEG, 1 / FS)
    for nm, wf in WINDOWS.items():
        ax[1, 1].plot(f, db(np.fft.rfft(uji * wf(N_SEG))), lw=0.9, label=nm)
    ax[1, 1].axvline(2.0, color="k", ls=":", lw=0.8)
    ax[1, 1].annotate("nada −40 dB", (2.0, -40), xytext=(2.4, -15), arrowprops=dict(arrowstyle="->"), fontsize=8)
    ax[1, 1].set(xlim=(0, 4), ylim=(-100, 3), title="Uji kebocoran: 1,25 Hz + 2,0 Hz",
                 xlabel="frekuensi (Hz)", ylabel="magnitudo relatif (dB)")
    ax[1, 1].legend(fontsize=8)
    fig.suptitle("Gambar 3.3 — Pengaruh window terhadap kebocoran spektral dan lebar main lobe", fontsize=10)
    C.simpan(fig, B, "gambar3_3_window.png")


# ---------------------------------------------------------------- 3.4
def zero_padding():
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
    f_a, f_b = 1.20, 1.35                      # dua nada berjarak 0,15 Hz
    for Nn, Nfft, gaya, lab in ((256, 256, "o-", "N = 256 (Δf = 0,39 Hz)"),
                                (256, 8192, "-", "N = 256 + zero-padding ke 8192"),
                                (2048, 8192, "-", "N = 2048 (Δf = 0,049 Hz)")):
        n = np.arange(Nn)
        x = np.sin(2 * np.pi * f_a * n / FS) + np.sin(2 * np.pi * f_b * n / FS)
        X = np.fft.rfft(x * L.jendela_hann(Nn), Nfft)
        ax[0].plot(np.fft.rfftfreq(Nfft, 1 / FS), np.abs(X) / np.abs(X).max(), gaya, ms=3, lw=1, label=lab)
    for v in (f_a, f_b):
        ax[0].axvline(v, color="k", ls=":", lw=0.8)
    ax[0].set(xlim=(0.5, 2.2), title="Dua nada 1,20 & 1,35 Hz",
              xlabel="frekuensi (Hz)", ylabel="magnitudo (dinormalisasi)")
    ax[0].legend(fontsize=8)
    # PPG berjalan: segmen yang sama dengan Bagian 2 (mulai 5 s setelah awal blok), tanpa window
    # (rectangular, sama seperti DFT Bagian 2). FFT boleh N > 1024.
    import bagian2_dft as B2
    d = io.muat(C.PESERTA, C.AKT_GERAK)
    _, x, acc = io.ambil_blok(d, C.BLOK)
    i0 = int(B2.MULAI * FS)
    for Nn, Nfft, gaya, lab in ((1024, 1024, "o-", "N = 1024 (Δf = 0,098 Hz)"),
                                (1024, 8192, "-", "N = 1024 + zero-padding ke 8192"),
                                (2048, 8192, "-", "N = 2048 (Δf = 0,049 Hz)")):
        s = x[i0:i0 + Nn]; s = s - s.mean()
        X = np.fft.rfft(s, Nfft)
        ff = np.fft.rfftfreq(Nfft, 1 / FS); m = (ff >= 0.8) & (ff <= 2.2)
        ax[1].plot(ff, np.abs(X) / np.abs(X[m]).max(), gaya, ms=3, lw=1, label=lab)
    am = np.sqrt((acc[:, i0:i0 + 2048] ** 2).sum(0)); am = am - am.mean()
    fa = np.fft.rfftfreq(2048, 1 / FS); A = np.abs(np.fft.rfft(am)); mm = (fa >= 0.5) & (fa <= 4)
    f_g = fa[mm][np.argmax(A[mm])]
    ax[1].axvline(f_g, color="r", ls=":", lw=1, label=f"frekuensi gerak akselerometer {f_g:.2f} Hz".replace(".", ","))
    ax[1].set(xlim=(0.8, 2.2), ylim=(0, 1.1), title=f"PPG {C.PESERTA} berjalan", xlabel="frekuensi (Hz)",
              ylabel="magnitudo (dinormalisasi)")
    ax[1].legend(fontsize=8)
    fig.suptitle("Gambar 3.4 — Zero-padding memperhalus kurva (interpolasi spektrum) tetapi resolusi tetap fs/N data asli",
                 fontsize=10)
    C.simpan(fig, B, "gambar3_4_zero_padding.png")
    print("\n[3.4] Zero-padding: N=256 -> Δf = 0,391 Hz; dua nada berjarak 0,15 Hz tetap satu puncak meski dipadding ke 8192;")
    print("      baru terpisah pada N = 2048 (Δf = 0,049 Hz). Grafik: gambar3_4_zero_padding.png")
    print(f"      PPG berjalan: N = 1024 (juga bila dipadding ke 8192) memberi satu punuk; N = 2048 memisahkan")
    print(f"      puncak jantung dan puncak gerakan (akselerometer {f_g:.3f} Hz).")


# ---------------------------------------------------------------- 3.5 & 3.6
def kurtosis(v):
    v = np.asarray(v, float)
    m, s = v.mean(), v.std()
    return np.mean((v - m) ** 4) / s ** 4


def spektrum_penuh():
    fig, ax = plt.subplots(2, 1, figsize=(14, 9))
    warna = dict(still="C0", chewing="C3", speaking="C4", walking="C1", running="C2")
    for akt, c in warna.items():
        if not io.ada(C.PESERTA, akt):
            continue
        d = io.muat(C.PESERTA, akt)
        t, x, a = io.ambil_blok(d, C.BLOK)
        x = x - x.mean()
        f = np.fft.rfftfreq(len(x), 1 / FS)
        X = np.fft.rfft(x * L.jendela_hann(len(x)))
        ax[0].semilogy(f, np.abs(X) / len(x), lw=0.6, color=c, label=C.NAMA_AKT.get(akt, akt))
        if akt in ("still", "walking", "running"):
            z = f <= 8
            ax[1].plot(f[z], np.abs(X[z]) / np.abs(X[z & (f > 0.4)]).max(), lw=1.1, color=c)
            am = np.sqrt((a ** 2).sum(0)); am = am - am.mean()
            A = np.abs(np.fft.rfft(am * L.jendela_hann(len(am))))
            ax[1].plot(f[z], A[z] / A[z & (f > 0.4)].max() - 1.2, lw=0.9, color=c, ls="--")
            fa = f[z & (f >= 0.5) & (f <= 4)][np.argmax(A[z & (f >= 0.5) & (f <= 4)])]
            if akt != "still":
                ax[1].axvline(fa, color=c, ls=":", lw=1)
    for a_ in ax:
        a_.axvspan(0, C.FP1, color="red", alpha=0.08)
        a_.axvspan(C.FP1, C.FP2, color="green", alpha=0.08)
        a_.axvspan(C.FP2, 50, color="orange", alpha=0.05)
    ax[0].set(xlim=(0, 50), title=f"{C.PESERTA}: spektrum PPG penuh (blok setelan 4, Hann). Merah < 0,5 Hz drift, "
              "hijau 0,5–4 Hz pita HR, oranye > 4 Hz derau", xlabel="frekuensi (Hz)", ylabel="|X(f)|/N (count)")
    ax[0].legend(ncol=5, fontsize=8)
    ax[1].set(xlim=(0, 8), title="Zoom 0–8 Hz: PPG (garis), |akselerometer| digeser −1,2 (putus-putus), "
              "frekuensi gerak IMU (titik-titik)", xlabel="frekuensi (Hz)", ylabel="magnitudo (dinormalisasi)")
    fig.suptitle("Gambar 3.5 — Spektrum sinyal penuh dan penentuan pita sinyal vs pita gangguan", fontsize=10)
    C.simpan(fig, B, "gambar3_5_spektrum_penuh.png")

    # tabel semua peserta
    rows = []
    for pid in io.daftar_peserta():
        for akt in C.AKT_SEMUA:
            if not io.ada(pid, akt):
                continue
            d = io.muat(pid, akt)
            t, x, a = io.ambil_blok(d, C.BLOK)
            x = x - x.mean()
            f = np.fft.rfftfreq(len(x), 1 / FS)
            P = np.abs(np.fft.rfft(x * L.jendela_hann(len(x)))) ** 2
            b = lambda lo, hi: 100 * P[(f >= lo) & (f < hi)].sum() / P.sum()
            pita = (f >= 0.4) & (f <= 4)
            fd = f[pita][np.argmax(P[pita])]
            am = np.sqrt((a ** 2).sum(0)); am = am - am.mean()
            A = np.abs(np.fft.rfft(am * L.jendela_hann(len(am)))) ** 2
            fa = f[pita][np.argmax(A[pita])]
            rows.append(dict(peserta=pid, aktivitas=akt, daya_lt0_5=b(0, 0.5), daya_0_5_4=b(0.5, 4),
                             daya_4_8=b(4, 8), daya_gt8=b(8, 51), f_dominan_PPG=fd, f_dominan_IMU=fa,
                             PPG_cocok_IMU=abs(fd - fa) <= 0.1, kurtosis_spektral=kurtosis(P[pita])))
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{C.out_dir(B)}/spektrum_per_peserta.csv", index=False)
    g = tab.groupby("aktivitas").agg(
        daya_lt0_5=("daya_lt0_5", "mean"), daya_0_5_4=("daya_0_5_4", "mean"), daya_4_8=("daya_4_8", "mean"),
        daya_gt8=("daya_gt8", "mean"),
        puncak_PPG_IMU=("PPG_cocok_IMU", "mean"), kurtosis_spektral=("kurtosis_spektral", "median"),
        n=("peserta", "count")).reindex(C.AKT_SEMUA)
    for k in ("puncak_PPG_IMU",):
        g[k] = 100 * g[k].astype(float)
    print("\n[3.5] Komposisi daya PPG (% daya, blok setelan 4) & asal puncak dominan 0,4–4 Hz — rata-rata semua peserta:")
    print("      puncak_PPG_IMU = % rekaman yang puncak dominannya = frekuensi gerak IMU (±0,1 Hz)")
    print(g.round(2).to_string())
    g.to_csv(f"{C.out_dir(B)}/ringkasan_pita.csv")
    print("\n[3.6] Perbandingan dengan paper EarSet:")
    print("  - Paper memakai pita HR [0,4, 4] Hz; kami memakai pita lolos 0,5–4 Hz (30–240 bpm).")
    print("  - Paper melaporkan spectral kurtosis lebih tinggi untuk sinyal bersih (puncak Fourier lebih tajam).")
    print(f"    Kurtosis spektral median (definisi kami: kurtosis nilai |X|² pada 0,4–4 Hz): "
          + ", ".join(f"{a}={v:.1f}" for a, v in g.kurtosis_spektral.items() if not np.isnan(v)))
    print("  - Paper tidak menampilkan PSD/FFT, jadi perbandingan pita gangguan bersifat kualitatif.")
    return tab


def main():
    print("=" * 78 + "\nBAGIAN 3 — FFT\n" + "=" * 78)
    verifikasi()
    print("\n[3.2] Waktu komputasi:")
    waktu_komputasi()
    perbandingan_window()
    zero_padding()
    spektrum_penuh()


if __name__ == "__main__":
    main()
