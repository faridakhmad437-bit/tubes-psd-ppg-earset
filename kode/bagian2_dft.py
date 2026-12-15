"""
BAGIAN 2 — DFT (implementasi sendiri, tanpa FFT)
  2.1 Fungsi DFT langsung dari definisi -> psd_lib.dft()
  2.2 Diterapkan pada segmen pendek N = 1024 sampel (10,24 s)
  2.3 Plot spektrum magnitudo dan fasa, sumbu frekuensi dalam Hz
  2.4 Identifikasi komponen dominan dan kaitkan dengan fenomena fisik
Segmen: peserta C.PESERTA, blok setelan LED ke-4, mulai 5 s setelah awal blok.
"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config as C
import earset_io as io
import psd_lib as L

B = "bagian2"
N = 1024
MULAI = 5.0          # detik setelah awal blok


def segmen(akt):
    d = io.muat(C.PESERTA, akt, C.SISI, C.KANAL)
    t, x, a = io.ambil_blok(d, C.BLOK)
    i0 = int(MULAI * io.FS)
    return t[i0:i0 + N], x[i0:i0 + N], a[:, i0:i0 + N]


def puncak_lokal(mag, f, fmin, fmax, n_maks=8, rel=0.08):
    idx = [k for k in range(1, len(mag) - 1)
           if fmin <= f[k] <= fmax and mag[k] > mag[k - 1] and mag[k] >= mag[k + 1]]
    idx = [k for k in idx if mag[k] >= rel * max(mag[i] for i in idx)]
    return sorted(idx, key=lambda k: -mag[k])[:n_maks]


def tafsir(fk, hr_hz, cad_hz, df):
    if fk < 0.1:
        return "baseline drift (variasi sangat lambat)"
    for h in (1, 2, 3, 4):
        if abs(fk - h * hr_hz) <= 1.5 * df:
            return "denyut jantung (fundamental)" if h == 1 else f"harmonik ke-{h} denyut jantung"
    if cad_hz is not None:
        for h in (1, 2, 3):
            if abs(fk - h * cad_hz) <= 1.5 * df:
                return f"gerak tubuh/kepala ({'frekuensi langkah' if h == 1 else f'harmonik ke-{h} langkah'}, dari IMU)"
    if fk <= 0.5:
        return "respirasi / modulasi baseline"
    return "lainnya (derau / interaksi)"


def main():
    print("=" * 78 + "\nBAGIAN 2 — DFT (dari definisi, tanpa FFT)\n" + "=" * 78)
    zt, zhr, _ = io.baca_zephyr(C.PESERTA)
    fs = io.FS
    df = fs / N
    print(f"Segmen N = {N} sampel = {N / fs:.2f} s, resolusi Δf = fs/N = {df:.4f} Hz ({df * 60:.2f} bpm)")

    fig, ax = plt.subplots(3, 2, figsize=(15, 11))
    semua = []
    for j, akt in enumerate(["still", "walking"]):
        t, x, a = segmen(akt)
        x0 = x - x.mean()                                # DC (k=0) dibuang agar komponen AC terlihat
        t0 = time.perf_counter()
        X = L.dft(x0)
        dur = time.perf_counter() - t0
        f = L.sumbu_frekuensi(N, fs)
        half = N // 2 + 1
        mag = np.abs(X[:half]) / N
        mag[1:-1] *= 2                                   # spektrum satu sisi (amplitudo)
        fasa = np.angle(X[:half])
        f1 = f[:half]
        # IMU -> frekuensi gerak dominan (juga dengan DFT sendiri)
        am = np.sqrt((a ** 2).sum(0)); am = am - am.mean()
        A = np.abs(L.dft(am)[:half])
        kk = np.where((f1 >= 0.5) & (f1 <= 4))[0]
        cad = f1[kk[np.argmax(A[kk])]] if akt != "still" else None
        hr = io.hr_acuan(zt, zhr, t.mean(), lebar=N / fs)
        hr_hz = hr / 60 if not np.isnan(hr) else np.nan
        print(f"\n[{akt}] waktu DFT = {dur:.2f} s | HR Zephyr pada segmen = {hr:.1f} bpm ({hr_hz:.3f} Hz)"
              + (f" | frekuensi gerak dominan IMU = {cad:.3f} Hz" if cad else ""))

        ax[0, j].plot(f1, mag, lw=0.8)
        ax[0, j].set(yscale="log", title=f"{C.PESERTA} {akt}: |X[k]| satu sisi, 0–50 Hz", xlabel="frekuensi (Hz)",
                     ylabel="amplitudo (count ADC)", xlim=(0, 50))
        z = f1 <= 6
        ax[1, j].stem(f1[z], mag[z], basefmt=" ", markerfmt=".", linefmt="C0-")
        ax[1, j].axvline(hr_hz, color="r", ls=":", label=f"HR Zephyr {hr:.0f} bpm")
        if cad:
            ax[1, j].axvline(cad, color="g", ls="--", label=f"gerak (IMU) {cad:.2f} Hz")
        idx = puncak_lokal(mag, f1, 0.05, 10)
        for k in idx[:5]:
            ax[1, j].annotate(f"{f1[k]:.2f} Hz", (f1[k], mag[k]), textcoords="offset points", xytext=(3, 4), fontsize=7)
        ax[1, j].set(title="Zoom 0–6 Hz: magnitudo", xlabel="frekuensi (Hz)", ylabel="amplitudo (count ADC)")
        ax[1, j].legend(fontsize=7)
        ambang = 0.05 * mag[z].max()
        kuat = z & (mag >= ambang)
        ax[2, j].plot(f1[z], fasa[z], ".", ms=2, color="0.7", label="semua bin")
        ax[2, j].plot(f1[kuat], fasa[kuat], "o", ms=4, color="C3", label="bin dengan |X| ≥ 5% maks")
        ax[2, j].set(title="Zoom 0–6 Hz: fasa ∠X[k]", xlabel="frekuensi (Hz)", ylabel="fasa (rad)", ylim=(-np.pi - 0.2, np.pi + 0.2))
        ax[2, j].legend(fontsize=7)

        for k in idx:
            semua.append(dict(aktivitas=akt, f_Hz=round(f1[k], 4), f_bpm=round(f1[k] * 60, 1),
                              amplitudo=round(mag[k], 2), fasa_rad=round(fasa[k], 3),
                              tafsiran=tafsir(f1[k], hr_hz, cad, df)))
    fig.suptitle(f"Gambar 2 — Spektrum DFT (implementasi sendiri), N = {N}, fs = {fs:.0f} Hz, Δf = {df:.3f} Hz", fontsize=10)
    C.simpan(fig, B, "gambar2_dft_magnitudo_fasa.png")

    tab = pd.DataFrame(semua)
    tab.to_csv(f"{C.out_dir(B)}/komponen_dominan.csv", index=False)
    print("\n[2.4] Komponen dominan (puncak lokal 0,05–10 Hz, urut amplitudo):")
    print(tab.to_string(index=False))
    np.save(f"{C.out_dir(B)}/segmen_still.npy", segmen("still")[1])     # dipakai Bagian 3


if __name__ == "__main__":
    main()
