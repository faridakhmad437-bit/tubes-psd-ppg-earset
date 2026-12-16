"""
earset_io.py — membaca dataset EarSet (Montanari, Ferlini dkk., Scientific Data 10:850, 2023)
Data: Zenodo 10.5281/zenodo.8142332, file EarSet_v1.zip (md5 0a1996071d8a741ddccc5467c35ef34a).

Sesuai arahan bimbingan (15 Des 2026), hanya data EARBUDS yang dipakai (PPG + IMU di ear-tip);
data sabuk dada Zephyr tidak dipakai.

Penanganan data (ditemukan saat pengecekan, tidak tertulis di dokumentasi):
  1. Awal file IMU berisi ±30 sampel sisa rekaman sebelumnya (timestamp melompat mundur)
     -> sampel sebelum lompatan dibuang.
  2. Setelan LED PPG berganti tiap 30 s (baris '#...') -> sinyal diolah per blok.
"""
import os
from io import StringIO
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("EARSET_DIR", os.path.join(BASE, "..", "Dataset"))
FS = 100.0                                        # Hz (paper)
SETELAN_LED = {0: "setelan 1", 1: "setelan 2", 2: "setelan 3", 3: "setelan 4"}


def daftar_peserta():
    return sorted([p for p in os.listdir(DATA_DIR) if p.startswith("P") and p[1:].isdigit()],
                  key=lambda s: int(s[1:]))


def _path(pid, akt, jenis, sisi):
    return os.path.join(DATA_DIR, pid, "EARBUDS", f"{pid[1:]}-{akt}-{jenis}-{sisi}.csv")


def ada(pid, akt, sisi="left"):
    return os.path.exists(_path(pid, akt, "ppg", sisi))


def baca_ppg(pid, akt, sisi="left"):
    """DataFrame kolom timestamp, green, ir, red, cfg (indeks blok setelan LED) + teks penanda."""
    blok, penanda = [[]], []
    with open(_path(pid, akt, "ppg", sisi)) as fh:
        for line in fh:
            if line.startswith("#"):
                blok.append([]); penanda.append(line.strip()); continue
            blok[-1].append(line)
    header = blok[0][0]
    dfs = []
    for i, b in enumerate(blok):
        d = pd.read_csv(StringIO("".join(b) if i == 0 else header + "".join(b)))
        d["cfg"] = i
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True), penanda


def baca_imu(pid, akt, sisi="left"):
    """IMU tanpa sampel sisa rekaman sebelumnya; akselerometer dalam milli-g, giroskop milli-dps."""
    d = pd.read_csv(_path(pid, akt, "imu", sisi))
    lompat = np.where(np.diff(d.timestamp.values) < 0)[0]
    n_buang = int(lompat[0] + 1) if len(lompat) else 0
    d = d.iloc[n_buang:].reset_index(drop=True)
    for k in ("ax", "ay", "az"):
        d[k] = d[k] * 0.061
    for k in ("gx", "gy", "gz"):
        d[k] = d[k] * 17.5
    return d, n_buang


def muat(pid, akt, sisi="left", kanal="green"):
    """PPG + akselerometer yang sudah disejajarkan ke timestamp PPG."""
    pp, penanda = baca_ppg(pid, akt, sisi)
    im, n_buang = baca_imu(pid, akt, sisi)
    t = pp.timestamp.values / 1000.0
    ti = im.timestamp.values / 1000.0
    acc = np.vstack([np.interp(t, ti, im[k].values) for k in ("ax", "ay", "az")])
    return dict(pid=pid, akt=akt, t=t, ppg=pp[kanal].values.astype(float), semua=pp,
                cfg=pp.cfg.values, penanda=penanda, acc=acc, imu=im, imu_dibuang=n_buang)


def ambil_blok(d, c, buang_awal=50):
    """Satu blok setelan LED (buang 0,5 s awal: transien saat setelan berganti)."""
    m = np.where(d["cfg"] == c)[0][buang_awal:]
    return d["t"][m], d["ppg"][m], d["acc"][:, m]
