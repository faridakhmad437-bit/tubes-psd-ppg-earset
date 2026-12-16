"""Pengaturan bersama semua bagian. Ubah di sini jika ingin menganalisis peserta/blok lain."""
import os
import sys
for _s in (sys.stdout, sys.stderr):            # agar teks (Δ, ≥, –) aman di konsol Windows / saat dialihkan ke file
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PESERTA = os.environ.get("PESERTA", "P2")   # peserta studi kasus utama
SISI = "left"                               # telinga kiri
KANAL = "green"                             # PPG hijau (kanal yang dianalisis paper, Fig. 9)
BLOK = 3                                    # blok setelan LED ke-4 (yang dianalisis paper)
AKT_UTAMA = ["still", "walking", "running"]
AKT_GERAK = "walking"                       # aktivitas pembanding untuk DFT diam vs bergerak (bimbingan 15 Des)
AKT_SEMUA = ["still", "nod", "shake", "tilt", "chewing", "speaking", "walking", "running"]
NAMA_AKT = {"still": "diam", "nod": "mengangguk", "shake": "menggeleng", "tilt": "memiringkan kepala",
            "chewing": "mengunyah", "speaking": "bicara", "walking": "berjalan", "running": "berlari"}

# Spesifikasi filter (dijustifikasi di Bagian 3.5 dan 4.1)
FP1, FP2 = 0.5, 4.0      # pita lolos (Hz): HR 30–240 bpm
FS1, FS2 = 0.1, 8.0      # tepi pita henti (Hz)
RP_DB = 1.0              # riak pita lolos maks (dB)
AS_DB = 40.0             # redaman pita henti min (dB)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def out_dir(bagian):
    d = os.path.join(OUT, bagian)
    os.makedirs(d, exist_ok=True)
    return d


plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight"})


# Ukuran akhir grafik di laporan IEEE (inci): 1 kolom ±3,4 in, lebar halaman ±7,0 in.
# Versi laporan digambar ulang pada ukuran cetaknya, dengan teks 7 pt, agar hemat tempat dan tetap terbaca.
UKURAN_LAPORAN = {
    "gambar1_4_domain_waktu.png": (6.9, 3.5),
    "gambar2_dft_diam_vs_gerak.png": (3.25, 4.3),
    "gambar3_2_waktu_komputasi.png": (3.4, 2.3),
    "gambar3_3_window.png": (3.2, 3.1),
    "gambar3_4_zero_padding.png": (3.25, 2.0),
    "gambar3_5_spektrum_penuh.png": (3.25, 3.0),
    "gambar4_1_respons_frekuensi.png": (3.25, 3.3),
    "gambar4_2_impuls_kutub_nol.png": (3.25, 3.4),
    "gambar4_3_hasil_sinyal.png": (3.25, 4.6),
}
PT_LAPORAN = 7


def _versi_laporan(fig, ukuran):
    """Ubah figure ke ukuran cetak laporan: teks 7 pt, judul panel dibungkus,
    semua legenda digabung menjadi satu legenda di bawah grafik."""
    import math
    import textwrap
    from matplotlib.text import Text
    fig.set_size_inches(*ukuran)
    utama = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
    anak = [c for ax in utama for c in getattr(ax, "child_axes", [])]
    utama = [ax for ax in utama if ax not in anak]
    entri = {}
    for ax in utama:
        if ax.get_legend() is None:
            continue
        for h, lab in zip(*ax.get_legend_handles_labels()):
            entri.setdefault(lab, h)
        ax.get_legend().remove()
    for t in fig.findobj(Text):
        if t.get_text():
            t.set_fontsize(PT_LAPORAN)
    for ax in utama:
        lebar = ax.get_position().width * ukuran[0]
        maks = max(18, int(lebar * 72 / (PT_LAPORAN * 0.5)))
        judul = ax.get_title()
        if judul:
            ax.set_title("\n".join(textwrap.wrap(judul, maks)), fontsize=PT_LAPORAN, pad=3)
        ax.tick_params(labelsize=PT_LAPORAN, length=2, pad=1.5)
        ax.xaxis.labelpad = 1.5
        ax.yaxis.labelpad = 1.5
    for c in anak:                       # inset zoom: tanpa teks agar tidak bertumpuk
        c.set_title("")
        c.tick_params(labelbottom=False, labelleft=False, length=1.5)
    bawah = 0.0
    if entri:
        ncol = 2 if ukuran[0] < 5 else 3
        maks = int((ukuran[0] * 72 / ncol - 26) / (PT_LAPORAN * 0.5))
        label = ["\n".join(textwrap.wrap(k, maks)) for k in entri]
        tinggi = max(lab.count("\n") + 1 for lab in label)
        baris = math.ceil(len(entri) / ncol) * tinggi
        fig.legend(list(entri.values()), label, loc="lower center", ncol=ncol,
                   frameon=False, fontsize=PT_LAPORAN, handlelength=1.8, columnspacing=1.0,
                   borderaxespad=0.1, labelspacing=0.25)
        bawah = (baris * 0.125 + 0.05) / ukuran[1]
    fig.tight_layout(pad=0.3, h_pad=0.5, w_pad=0.5, rect=(0, bawah, 1, 1))


def simpan(fig, bagian, nama):
    """Simpan dua versi grafik:
    - output/<bagian>/<nama>      : dengan judul, ukuran layar (untuk presentasi/cek cepat)
    - output/laporan/<nama>       : tanpa judul, ukuran cetak IEEE (UKURAN_LAPORAN), 300 dpi
    """
    p = os.path.join(out_dir(bagian), nama)
    try:
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    except Exception:
        pass
    fig.savefig(p)
    if fig._suptitle is not None:
        fig._suptitle.set_visible(False)
    try:
        if nama in UKURAN_LAPORAN:
            _versi_laporan(fig, UKURAN_LAPORAN[nama])
        else:
            fig.tight_layout()
    except Exception as e:
        print("  (penyesuaian ukuran laporan gagal:", e, ")")
    fig.savefig(os.path.join(out_dir("laporan"), nama), dpi=300)
    plt.close(fig)
    print(f"  grafik: output/{bagian}/{nama}  (+ output/laporan/{nama})")
