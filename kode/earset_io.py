"""
earset_io.py — membaca dataset EarSet (Montanari, Ferlini dkk., Scientific Data 10:850, 2023)
Data: Zenodo 10.5281/zenodo.8142332, file EarSet_v1.zip (md5 0a1996071d8a741ddccc5467c35ef34a).

Penanganan data (ditemukan saat pengecekan, tidak tertulis di dokumentasi):
  1. Awal file IMU berisi ±30 sampel sisa rekaman sebelumnya (timestamp melompat mundur)
     -> sampel sebelum lompatan dibuang.
  2. Jam Zephyr tidak sejajar dengan jam earbud (P0–P25 maju 1 jam; pada P15, P16,
     P22–P25 hari & bulan tertukar). Koreksi dipilih otomatis per peserta.
  3. HR Zephyr < 30 atau > 220 bpm dianggap tidak valid.
  4. Setelan LED PPG berganti tiap 30 s (baris '#...') -> sinyal diolah per blok.
"""
import os
import glob
import datetime as dt
from io import StringIO
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("EARSET_DIR", os.path.join(BASE, "..", "Dataset"))
FS = 100.0                                        # Hz (paper)
ZEPHYR_RUSAK = {"P3", "P4", "P7", "P8", "P10"}    # menurut paper/README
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


def _tukar_hari_bulan(ts):
    out = []
    for x in ts:
        d = dt.datetime.fromtimestamp(x, dt.timezone.utc)
        if d.day > 12:
            return None
        out.append(d.replace(month=d.day, day=d.month).timestamp())
    return np.array(out)


def baca_zephyr(pid):
    """HR Zephyr (1 Hz) dengan koreksi jam otomatis: dipilih kombinasi
    {tanggal asli / hari<->bulan ditukar} x {geser 0 / -1 jam} yang paling menutupi rekaman earbud."""
    if pid in ZEPHYR_RUSAK:
        return None, None, dict(catatan="data Zephyr rusak (paper)")
    z = pd.read_csv(os.path.join(DATA_DIR, pid, "ZEPHYR", f"{pid[1:]}_Summary.csv"))
    zt0 = z.Timestamp.values / 1000.0
    awal = []
    for f in glob.glob(os.path.join(DATA_DIR, pid, "EARBUDS", "*-ppg-*.csv")):
        with open(f) as fh:
            fh.readline()
            awal.append(int(fh.readline().split(",")[0]) / 1000.0)
    e0, e1 = min(awal), max(awal) + 120
    calon = []
    for tukar in (False, True):
        zt = _tukar_hari_bulan(zt0) if tukar else zt0
        if zt is None:
            continue
        for jam in (0, -1):
            ztt = zt + 3600 * jam
            calon.append((((ztt >= e0) & (ztt <= e1)).mean(), tukar, jam, ztt))
    cakup, tukar, jam, zt = max(calon, key=lambda c: c[0])
    hr = z.HR.values.astype(float)
    hr[(hr < 30) | (hr > 220)] = np.nan
    return zt, hr, dict(tukar_hari_bulan=tukar, geser_jam=jam, cakupan=round(cakup, 2),
                        hr_tidak_valid=int(np.isnan(hr).sum()), n=len(hr))


def hr_acuan(zt, zhr, t_tengah, lebar=8.0, min_valid=4):
    """Rata-rata HR Zephyr di jendela [t-lebar/2, t+lebar/2]; NaN jika < min_valid detik valid."""
    if zt is None:
        return np.nan
    m = (zt >= t_tengah - lebar / 2) & (zt <= t_tengah + lebar / 2)
    v = zhr[m]
    v = v[~np.isnan(v)]
    return v.mean() if len(v) >= min_valid else np.nan
