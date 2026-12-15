"""
BAGIAN 4 — Desain Filter (desain & implementasi filter DIKODING SENDIRI, lihat psd_lib.py)
  4.1 Spesifikasi filter sesuai karakteristik gangguan (dari Bagian 3.5)
  4.2 FIR (window Kaiser) + analisis hasil
  4.3 IIR (Butterworth, transformasi bilinear) + analisis + perbandingan dengan FIR
  4.4 Tanpa fungsi filter pustaka: konvolusi & persamaan beda ditulis sendiri
  4.5 Perbandingan dengan filter di paper (Butterworth orde 4, 0,4–4 Hz)
np.fft dipakai hanya untuk ANALISIS hasil (spektrum, estimasi HR), bukan untuk memfilter.
"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config as C
import earset_io as io
import psd_lib as L

B = "bagian4"
FS = io.FS
TEPI = 7.0             # s: jendela HR yang pusatnya < 7 s dari tepi blok tidak dinilai (transien filter)


def rancang():
    h_fir, info_fir = L.desain_fir_kaiser(C.FP1, C.FP2, C.FS1, C.FS2, FS, C.RP_DB, C.AS_DB)
    n_iir, lam = L.orde_butterworth(C.FP1, C.FP2, C.FS1, C.FS2, FS, C.RP_DB, C.AS_DB)
    sos_iir, kutub_iir = L.desain_iir_butter(C.FP1, C.FP2, FS, n_iir, Rp_dB=C.RP_DB)
    sos_paper, kutub_paper = L.desain_iir_butter(0.4, 4.0, FS, 4)          # replika paper (titik -3 dB)
    return dict(h_fir=h_fir, info_fir=info_fir, n_iir=n_iir, lam=lam, sos_iir=sos_iir,
                kutub_iir=kutub_iir, sos_paper=sos_paper, kutub_paper=kutub_paper)


def terapkan(x, R):
    """Semua varian filter pada satu blok (mean dibuang dulu)."""
    x = x - x.mean()
    pad = int(3 * FS)
    return {
        "Tanpa filter": x,
        "FIR (Kaiser)": L.fir_kompensasi_delay(x, R["h_fir"]),
        "IIR kausal": L.filter_sos(R["sos_iir"], x),
        "IIR fase-nol": L.filtfilt_sos(R["sos_iir"], x, pad=pad),
        "Replika paper": L.filtfilt_sos(R["sos_paper"], x, pad=pad),
    }


def hr_fft(x, fs, win=8.0, step=2.0, nfft=4096):
    W, S = int(win * fs), int(step * fs)
    w = L.jendela_hann(W)
    f = np.fft.rfftfreq(nfft, 1 / fs)
    pita = (f >= C.FP1) & (f <= C.FP2)
    tc, hr = [], []
    for s in range(0, len(x) - W + 1, S):
        seg = x[s:s + W]
        P = np.abs(np.fft.rfft((seg - seg.mean()) * w, nfft))
        hr.append(60 * f[pita][np.argmax(P[pita])]); tc.append((s + W / 2) / fs)
    return np.array(tc), np.array(hr)


def daya_pita(x, lo, hi):
    f = np.fft.rfftfreq(len(x), 1 / FS)
    P = np.abs(np.fft.rfft(x * L.jendela_hann(len(x)))) ** 2
    return P[(f >= lo) & (f < hi)].sum()


# ------------------------------------------------------------------ 4.1
def cetak_spesifikasi(R):
    print("\n[4.1] Spesifikasi filter (band-pass), fs = 100 Hz")
    spes = pd.DataFrame([
        ["Pita lolos", f"{C.FP1}–{C.FP2} Hz", "HR fisiologis 30–240 bpm; puncak dominan PPG saat diam ada di pita ini (Bagian 3.5)"],
        ["Tepi henti bawah", f"{C.FS1} Hz", "baseline drift menyumbang daya terbesar di bawah 0,5 Hz (Bagian 3.5)"],
        ["Tepi henti atas", f"{C.FS2} Hz", "di atas ±8 Hz hanya derau pita lebar sensor/ADC"],
        ["Riak pita lolos", f"≤ {C.RP_DB} dB", "amplitudo pulsa tidak boleh berubah berarti"],
        ["Redaman pita henti", f"≥ {C.AS_DB} dB", "baseline drift ±2 orde lebih besar dari pulsa -> diredam ≥ 100×"],
    ], columns=["Parameter", "Nilai", "Justifikasi"])
    print(spes.to_string(index=False))
    spes.to_csv(f"{C.out_dir(B)}/spesifikasi_filter.csv", index=False)
    i = R["info_fir"]
    print(f"\n  FIR Kaiser: δ = {min(i['delta_p'], i['delta_s']):.4f}, A = {i['A_dB']:.1f} dB, β = {i['beta']:.3f}, "
          f"orde rumus = {i['orde_rumus']}, orde akhir = {i['orde']} (panjang {i['panjang']}), "
          f"cutoff ideal {i['fc1']:.2f} & {i['fc2']:.2f} Hz, delay grup = {i['delay_sampel']:.0f} sampel = {i['delay_detik']:.2f} s")
    print(f"             hasil: riak pita lolos {i['riak_dB']:.3f} dB, redaman pita henti {i['redaman_dB']:.2f} dB")
    print(f"  IIR Butterworth: λs = {R['lam']:.3f} -> orde prototipe n = {R['n_iir']} -> orde band-pass {2 * R['n_iir']} "
          f"({len(R['sos_iir'])} seksi orde-2); |kutub| maks = {np.abs(R['kutub_iir']).max():.5f} (<1 -> stabil)")
    print(f"  Replika paper: Butterworth orde 4 (band-pass orde 8), -3 dB di 0,4 & 4 Hz; |kutub| maks = "
          f"{np.abs(R['kutub_paper']).max():.5f}")


# ------------------------------------------------------------------ 4.2/4.3 respons
def grafik_respons(R):
    f = np.linspace(0.005, FS / 2, 20000)
    H_fir = L.respons_frekuensi(R["h_fir"], [1.0], f, FS)
    H_iir = L.respons_frekuensi_sos(R["sos_iir"], f, FS)
    H_pap = L.respons_frekuensi_sos(R["sos_paper"], f, FS)
    rows = []
    for nm, H in (("FIR Kaiser", H_fir), ("IIR Butterworth", H_iir), ("Replika paper (BW-4, 0,4–4 Hz)", H_pap)):
        dB = 20 * np.log10(np.abs(H) + 1e-15)
        lolos = (f >= C.FP1) & (f <= C.FP2)
        henti_b, henti_a = f <= C.FS1, f >= C.FS2
        tau = L.delay_grup(H, f, FS)
        rows.append(dict(filter=nm, riak_lolos_dB=dB[lolos].max() - dB[lolos].min(),
                         redaman_bawah_dB=-dB[henti_b].max(), redaman_atas_dB=-dB[henti_a].max(),
                         delay_grup_min_s=tau[lolos].min() / FS, delay_grup_maks_s=tau[lolos].max() / FS,
                         memenuhi_spesifikasi=(dB[lolos].max() - dB[lolos].min() <= C.RP_DB + 1e-6)
                         and (-dB[henti_b | henti_a].max() >= C.AS_DB - 1e-6)))
    tab = pd.DataFrame(rows)
    print("\n[4.2/4.3/4.5] Verifikasi respons terhadap spesifikasi:")
    print(tab.round(3).to_string(index=False))
    tab.to_csv(f"{C.out_dir(B)}/verifikasi_respons.csv", index=False)

    fig, ax = plt.subplots(2, 2, figsize=(15, 9))
    for H, lab, gaya in ((H_fir, "FIR Kaiser", "-"), (H_iir, f"IIR Butterworth orde {2 * R['n_iir']}", "-"),
                         (H_pap, "Replika paper: Butterworth orde 8 (4×2), 0,4–4 Hz", "--")):
        dB = 20 * np.log10(np.abs(H) + 1e-15)
        ax[0, 0].plot(f, dB, gaya, lw=1, label=lab)
        ax[0, 1].plot(f, dB, gaya, lw=1, label=lab)
        ax[1, 0].plot(f, np.unwrap(np.angle(H)), gaya, lw=1, label=lab)
        tau = L.delay_grup(H, f, FS) / FS
        tau[dB < -40] = np.nan                     # fasa tak bermakna di pita henti (|H| ≈ 0)
        ax[1, 1].plot(f, tau, gaya, lw=1, label=lab)
    for a in (ax[0, 0], ax[0, 1]):
        a.fill_between([0, C.FS1], -C.AS_DB, 10, color="red", alpha=0.12, label="daerah terlarang (spesifikasi)")
        a.fill_between([C.FS2, FS / 2], -C.AS_DB, 10, color="red", alpha=0.12)
        a.fill_between([C.FP1, C.FP2], -200, -C.RP_DB, color="red", alpha=0.12)
    ax[0, 0].set(xscale="log", xlim=(0.01, 50), ylim=(-120, 5), title="Respons magnitudo + masker spesifikasi",
                 xlabel="frekuensi (Hz, skala log)", ylabel="|H| (dB)")
    ax[0, 0].legend(fontsize=7, loc="lower center")
    ax[0, 1].set(xlim=(0, 6), ylim=(-3, 0.5), title="Zoom pita lolos", xlabel="frekuensi (Hz)", ylabel="|H| (dB)")
    ax[1, 0].set(xlim=(0, 10), title="Respons fasa (unwrapped)", xlabel="frekuensi (Hz)", ylabel="fasa (rad)")
    ax[1, 1].set(xlim=(0, 10), ylim=(0, 6), title="Delay grup (hanya di daerah |H| > −40 dB)", xlabel="frekuensi (Hz)", ylabel="delay (s)")
    ax[1, 1].axvspan(C.FP1, C.FP2, color="green", alpha=0.08)
    ax[1, 1].legend(fontsize=7)
    fig.suptitle("Gambar 4.1 — Respons frekuensi filter FIR, IIR, dan replika filter paper", fontsize=10)
    C.simpan(fig, B, "gambar4_1_respons_frekuensi.png")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    n = (np.arange(len(R["h_fir"])) - (len(R["h_fir"]) - 1) / 2) / FS
    ax[0].plot(n, R["h_fir"], lw=0.8)
    ax[0].set(title=f"Respons impuls FIR ({len(R['h_fir'])} koefisien, simetris)", xlabel="waktu relatif pusat (s)", ylabel="h[n]")
    imp = np.zeros(int(10 * FS)); imp[0] = 1
    ax[1].plot(np.arange(len(imp)) / FS, L.filter_sos(R["sos_iir"], imp), lw=0.8)
    ax[1].set(title="Respons impuls IIR (persamaan beda)", xlabel="waktu (s)", ylabel="h[n]")
    th = np.linspace(0, 2 * np.pi, 400)
    ax[2].plot(np.cos(th), np.sin(th), "k", lw=0.6)
    ax[2].plot(R["kutub_iir"].real, R["kutub_iir"].imag, "x", ms=7, label="kutub IIR")
    ax[2].plot([1, -1], [0, 0], "o", mfc="none", ms=9, label=f"nol (z=±1, masing-masing {R['n_iir']}×)")
    ax[2].set(aspect="equal", title="Diagram kutub-nol IIR", xlabel="Re{z}", ylabel="Im{z}")
    ax[2].legend(fontsize=7, loc="upper left")
    ins = ax[2].inset_axes([0.08, 0.06, 0.5, 0.42])
    ins.plot(np.cos(th), np.sin(th), "k", lw=0.6)
    ins.plot(R["kutub_iir"].real, R["kutub_iir"].imag, "x")
    ins.plot([1], [0], "o", mfc="none", color="C1")
    ins.set(xlim=(0.94, 1.005), ylim=(-0.04, 0.04))
    ins.set_title("zoom dekat z = 1", fontsize=7)
    ins.tick_params(labelsize=6)
    fig.suptitle("Gambar 4.2 — Respons impuls dan kestabilan", fontsize=10)
    C.simpan(fig, B, "gambar4_2_impuls_kutub_nol.png")


# ------------------------------------------------------------------ hasil pada sinyal
def grafik_sinyal(R):
    zt, zhr, _ = io.baca_zephyr(C.PESERTA)
    fig, ax = plt.subplots(3, 2, figsize=(15, 11))
    for j, akt in enumerate(["still", "walking"]):
        d = io.muat(C.PESERTA, akt)
        t, x, _ = io.ambil_blok(d, C.BLOK)
        y = terapkan(x, R)
        tt = t - t[0]
        m = (tt >= 10) & (tt < 18)
        ax[0, j].plot(tt[m], y["Tanpa filter"][m], color="0.6", lw=1, label="raw (mean dibuang)")
        ax[0, j].plot(tt[m], y["FIR (Kaiser)"][m], lw=1.2, label="FIR (delay dikompensasi)")
        ax[0, j].plot(tt[m], y["IIR fase-nol"][m], "--", lw=1.2, label="IIR fase-nol")
        ax[0, j].set(title=f"{C.PESERTA} {akt}: domain waktu, 8 s", xlabel="waktu dalam blok (s)", ylabel="PPG (count)")
        ax[0, j].legend(fontsize=7)
        ax[1, j].plot(tt[m], y["FIR (Kaiser)"][m], lw=1.2, label="FIR (delay dikompensasi)")
        ax[1, j].plot(tt[m], y["IIR kausal"][m], lw=1.2, label="IIR kausal (tanpa kompensasi)")
        ax[1, j].plot(tt[m], y["IIR fase-nol"][m], "--", lw=1, label="IIR fase-nol")
        ax[1, j].set(title="Efek fasa: IIR kausal tertinggal & bentuk pulsa berubah", xlabel="waktu dalam blok (s)",
                     ylabel="PPG terfilter (count)")
        ax[1, j].legend(fontsize=7)
        f = np.fft.rfftfreq(len(x), 1 / FS)
        for nm, gaya in (("Tanpa filter", "-"), ("FIR (Kaiser)", "-"), ("IIR fase-nol", "--")):
            v = y[nm][int(3 * FS):-int(3 * FS)]
            P = np.abs(np.fft.rfft(v * L.jendela_hann(len(v))))
            ax[2, j].semilogy(np.fft.rfftfreq(len(v), 1 / FS), P / len(v), gaya, lw=0.8, label=nm)
        hr = io.hr_acuan(zt, zhr, t.mean(), lebar=t[-1] - t[0])
        ax[2, j].axvline(hr / 60, color="r", ls=":", label=f"HR Zephyr {hr:.0f} bpm")
        ax[2, j].set(xlim=(0, 15), title="Spektrum sebelum vs sesudah filter", xlabel="frekuensi (Hz)", ylabel="|X(f)|/N (count)")
        ax[2, j].legend(fontsize=7)
    fig.suptitle("Gambar 4.3 — Hasil filter pada sinyal PPG (blok setelan 4)", fontsize=10)
    C.simpan(fig, B, "gambar4_3_hasil_sinyal.png")


# ------------------------------------------------------------------ evaluasi semua peserta
def evaluasi(R):
    rows_hr, rows_daya = [], []
    waktu = {k: 0.0 for k in ("FIR (Kaiser)", "IIR kausal", "IIR fase-nol")}
    n_sampel = 0
    for pid in io.daftar_peserta():
        zt, zhr, _ = io.baca_zephyr(pid)
        for akt in C.AKT_SEMUA:
            if not io.ada(pid, akt):
                continue
            d = io.muat(pid, akt)
            for c in np.unique(d["cfg"]):
                t, x, _ = io.ambil_blok(d, c)
                if len(x) < 20 * FS:
                    continue
                x0 = x - x.mean()
                t0 = time.perf_counter(); yf = L.fir_kompensasi_delay(x0, R["h_fir"]); waktu["FIR (Kaiser)"] += time.perf_counter() - t0
                t0 = time.perf_counter(); yc = L.filter_sos(R["sos_iir"], x0); waktu["IIR kausal"] += time.perf_counter() - t0
                t0 = time.perf_counter(); yz = L.filtfilt_sos(R["sos_iir"], x0, pad=int(3 * FS)); waktu["IIR fase-nol"] += time.perf_counter() - t0
                n_sampel += len(x0)
                y = {"Tanpa filter": x0, "FIR (Kaiser)": yf, "IIR kausal": yc, "IIR fase-nol": yz,
                     "Replika paper": L.filtfilt_sos(R["sos_paper"], x0, pad=int(3 * FS))}
                inti = slice(int(3 * FS), len(x0) - int(3 * FS))
                for nm, v in y.items():
                    vi, xi = v[inti], x0[inti]
                    rows_daya.append(dict(peserta=pid, aktivitas=akt, blok=c, filter=nm,
                                          redaman_lt0_1_dB=10 * np.log10(daya_pita(xi, 0, 0.1) / daya_pita(vi, 0, 0.1)),
                                          perubahan_0_5_4_dB=10 * np.log10(daya_pita(vi, 0.5, 4) / daya_pita(xi, 0.5, 4)),
                                          redaman_gt8_dB=10 * np.log10(daya_pita(xi, 8, 50) / daya_pita(vi, 8, 50)),
                                          korelasi_vs_FIR=np.corrcoef(vi, yf[inti])[0, 1]))
                    if zt is None:
                        continue
                    tc, hr = hr_fft(v, FS)
                    for cc, h in zip(tc, hr):
                        if cc < TEPI or cc > len(x0) / FS - TEPI:
                            continue
                        ref = io.hr_acuan(zt, zhr, t[0] + cc)
                        if not np.isnan(ref):
                            rows_hr.append(dict(peserta=pid, aktivitas=akt, blok=c, filter=nm, galat=abs(h - ref)))
    hr = pd.DataFrame(rows_hr)
    dy = pd.DataFrame(rows_daya)
    hr.to_csv(f"{C.out_dir(B)}/galat_hr_per_jendela.csv", index=False)
    dy.to_csv(f"{C.out_dir(B)}/redaman_per_blok.csv", index=False)

    urut = ["Tanpa filter", "FIR (Kaiser)", "IIR kausal", "IIR fase-nol", "Replika paper"]
    per_p = hr.groupby(["aktivitas", "filter", "peserta"]).galat.mean().reset_index()
    mae = per_p.groupby(["aktivitas", "filter"]).galat.mean().unstack()[urut].reindex(C.AKT_SEMUA)
    med = per_p.groupby(["aktivitas", "filter"]).galat.median().unstack()[urut].reindex(C.AKT_SEMUA)
    print(f"\n[Evaluasi] MAE HR vs Zephyr (bpm), rata-rata antar {per_p.peserta.nunique()} peserta, semua blok setelan:")
    print(mae.round(2).to_string())
    print("\n  median antar peserta:")
    print(med.round(2).to_string())
    mae.to_csv(f"{C.out_dir(B)}/mae_hr_rata2.csv"); med.to_csv(f"{C.out_dir(B)}/mae_hr_median.csv")
    rd = dy.groupby("filter")[["redaman_lt0_1_dB", "perubahan_0_5_4_dB", "redaman_gt8_dB", "korelasi_vs_FIR"]].median().reindex(urut)
    print("\n[Evaluasi] Median redaman daya per pita (dB) & korelasi bentuk gelombang terhadap FIR:")
    print(rd.round(2).to_string())
    rd.to_csv(f"{C.out_dir(B)}/redaman_ringkas.csv")

    L_fir = len(R["h_fir"]); n_sos = len(R["sos_iir"])
    beban = pd.DataFrame([
        ["FIR (Kaiser)", L_fir, L_fir - 1, R["info_fir"]["delay_detik"], waktu["FIR (Kaiser)"] / n_sampel * 1e6],
        ["IIR kausal", 4 * n_sos, 4 * n_sos, np.nan, waktu["IIR kausal"] / n_sampel * 1e6],
        ["IIR fase-nol", 8 * n_sos, 8 * n_sos, 0.0, waktu["IIR fase-nol"] / n_sampel * 1e6],
    ], columns=["filter", "perkalian/sampel", "penjumlahan/sampel", "delay (s)", "waktu terukur (µs/sampel)"])
    print("\n[Evaluasi] Beban komputasi (b1 = 0 pada tiap seksi IIR sehingga 4 perkalian/seksi):")
    print(beban.round(2).to_string(index=False))
    beban.to_csv(f"{C.out_dir(B)}/beban_komputasi.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
    xs = np.arange(len(C.AKT_SEMUA))
    for i, nm in enumerate(urut):
        ax[0].bar(xs + (i - 2) * 0.16, mae[nm].values, 0.16, label=nm)
        ax[1].bar(xs + (i - 2) * 0.16, med[nm].values, 0.16, label=nm)
    for a, jd in ((ax[0], "rata-rata"), (ax[1], "median")):
        a.set_xticks(xs, C.AKT_SEMUA, rotation=20)
        a.set(title=f"MAE estimasi HR vs Zephyr ({jd} antar peserta)", ylabel="MAE (bpm)", xlabel="aktivitas")
        a.legend(fontsize=7)
    fig.suptitle("Gambar 4.4 — Dampak filter terhadap estimasi denyut jantung (jendela 8 s, puncak spektrum 0,5–4 Hz)", fontsize=10)
    C.simpan(fig, B, "gambar4_4_mae_hr.png")


def main():
    print("=" * 78 + "\nBAGIAN 4 — DESAIN FILTER\n" + "=" * 78)
    R = rancang()
    cetak_spesifikasi(R)
    grafik_respons(R)
    grafik_sinyal(R)
    evaluasi(R)


if __name__ == "__main__":
    main()
