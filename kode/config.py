"""Pengaturan bersama semua bagian. Ubah di sini jika ingin menganalisis peserta/blok lain."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PESERTA = os.environ.get("PESERTA", "P2")   # peserta studi kasus utama
SISI = "left"                               # telinga kiri
KANAL = "green"                             # PPG hijau (kanal yang dianalisis paper, Fig. 9)
BLOK = 3                                    # blok setelan LED ke-4 (yang dianalisis paper)
AKT_UTAMA = ["still", "walking", "running"]
AKT_SEMUA = ["still", "nod", "shake", "tilt", "chewing", "speaking", "walking", "running"]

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


def simpan(fig, bagian, nama):
    """Simpan dua versi grafik:
    - output/<bagian>/<nama>      : dengan judul (untuk presentasi/cek cepat)
    - output/laporan/<nama>       : tanpa judul, 300 dpi (untuk LaTeX; judul ada di caption IEEE)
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
        fig.tight_layout()
    except Exception:
        pass
    fig.savefig(os.path.join(out_dir("laporan"), nama), dpi=300)
    plt.close(fig)
    print(f"  grafik: output/{bagian}/{nama}  (+ output/laporan/{nama})")
