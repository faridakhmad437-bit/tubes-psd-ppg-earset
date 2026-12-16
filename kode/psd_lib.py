"""
psd_lib.py — fungsi inti yang DIKODING SENDIRI (sesuai ketentuan Bagian 2 & 4)
==============================================================================
Isi:
  - dft()                : DFT langsung dari definisi (dua loop), tanpa FFT
  - jendela_*()          : window rectangular, Hann, Hamming, Kaiser (manual)
  - desain_fir_kaiser()  : desain FIR band-pass metode window (Kaiser) dari spesifikasi
  - konvolusi_fir()      : implementasi FIR y[n] = Σ h[k] x[n-k]
  - desain_iir_butter()  : desain IIR Butterworth band-pass via transformasi bilinear (manual)
  - filter_sos()         : implementasi IIR (persamaan beda, Direct Form II Transposed)
  - filtfilt_sos()       : IIR fase-nol (maju–mundur), juga manual
  - respons_frekuensi()  : evaluasi H(e^jω) dari koefisien (untuk analisis)
Tidak ada pemanggilan numpy.fft / scipy.signal di file ini.
"""
import math
import cmath
import numpy as np


# =============================================================================
# DFT (Bagian 2)
# =============================================================================
def dft(x):
    """X[k] = Σ_{n=0}^{N-1} x[n] · e^{-j2πkn/N},  k = 0..N-1.
    Implementasi langsung dari definisi: dua loop bersarang, kompleksitas O(N²)."""
    x = [complex(v) for v in x]
    N = len(x)
    X = [0j] * N
    for k in range(N):
        s = 0j
        for n in range(N):
            s += x[n] * cmath.exp(-2j * math.pi * k * n / N)
        X[k] = s
    return np.array(X)


def dft_satu_sisi(x, nfft=None):
    """Setengah spektrum DFT (k = 0..N/2) langsung dari definisi X[k] = Σ x[n] e^(-j2πkn/N),
    ditulis sebagai perkalian matriks (bukan FFT). Dipakai untuk ANALISIS di Bagian 4 agar
    Bagian 4 tidak memakai fungsi pustaka. nfft > len(x) berarti zero-padding."""
    x = np.asarray(x, float)
    N = len(x) if nfft is None else int(nfft)
    if N > len(x):
        x = np.concatenate([x, np.zeros(N - len(x))])
    n = np.arange(N)
    K = N // 2 + 1
    X = np.empty(K, complex)
    for k0 in range(0, K, 256):                      # per blok baris agar hemat memori
        k = np.arange(k0, min(K, k0 + 256))[:, None]
        X[k0:k0 + 256] = np.exp(-2j * np.pi * ((k * n) % N) / N) @ x
    return X


def frek_satu_sisi(N, fs):
    """Sumbu frekuensi untuk dft_satu_sisi (k = 0..N/2)."""
    return np.arange(N // 2 + 1) * fs / N


def sumbu_frekuensi(N, fs):
    """Frekuensi bin k (Hz): f_k = k·fs/N."""
    return np.arange(N) * fs / N


# =============================================================================
# WINDOW (manual)
# =============================================================================
def jendela_rect(N):
    return np.ones(N)


def jendela_hann(N):
    n = np.arange(N)
    return 0.5 - 0.5 * np.cos(2 * np.pi * n / (N - 1))


def jendela_hamming(N):
    n = np.arange(N)
    return 0.54 - 0.46 * np.cos(2 * np.pi * n / (N - 1))


def bessel_i0(x):
    """Fungsi Bessel termodifikasi orde-0, deret: I0(x) = Σ [(x/2)^k / k!]²."""
    s, term, k = 1.0, 1.0, 1
    while True:
        term *= (x / (2 * k)) ** 2
        s += term
        if term < 1e-14 * s:
            return s
        k += 1


def jendela_kaiser(N, beta):
    M = N - 1
    return np.array([bessel_i0(beta * math.sqrt(1 - (2 * n / M - 1) ** 2)) for n in range(N)]) / bessel_i0(beta)


# =============================================================================
# FIR (Bagian 4)
# =============================================================================
def _sinc(x):
    out = np.ones_like(x, dtype=float)
    nz = x != 0
    out[nz] = np.sin(np.pi * x[nz]) / (np.pi * x[nz])
    return out


def desain_fir_kaiser(fp1, fp2, fs1, fs2, fs, Rp_dB, As_dB):
    """FIR band-pass fase linear (Tipe I) metode window Kaiser.
    Spesifikasi: pita lolos [fp1, fp2], pita henti [0, fs1] ∪ [fs2, fs/2],
    riak pita lolos maks Rp_dB, redaman pita henti min As_dB.
    Rumus Kaiser: δ = min(δp, δs), A = -20log10 δ,
      β = 0.1102(A-8.7) (A>50) | 0.5842(A-21)^0.4 + 0.07886(A-21) (21≤A≤50) | 0,
      M = (A - 8) / (2.285·Δω),  Δω = transisi tersempit (rad/sampel)."""
    dp = (10 ** (Rp_dB / 20) - 1) / (10 ** (Rp_dB / 20) + 1)
    ds = 10 ** (-As_dB / 20)
    d = min(dp, ds)
    A = -20 * math.log10(d)
    if A > 50:
        beta = 0.1102 * (A - 8.7)
    elif A >= 21:
        beta = 0.5842 * (A - 21) ** 0.4 + 0.07886 * (A - 21)
    else:
        beta = 0.0
    dw = 2 * math.pi * min(fp1 - fs1, fs2 - fp2) / fs
    M0 = math.ceil((A - 8) / (2.285 * dw))
    M = M0 + (M0 % 2)               # orde genap -> panjang ganjil -> Tipe I (fase linear)
    fc1, fc2 = (fs1 + fp1) / 2, (fp2 + fs2) / 2        # cutoff ideal = tengah transisi
    f_uji = np.linspace(0, fs / 2, 4001)
    lolos = (f_uji >= fp1) & (f_uji <= fp2)
    henti = (f_uji <= fs1) | (f_uji >= fs2)
    for _ in range(200):            # rumus Kaiser hanya pendekatan -> naikkan M sampai spesifikasi terpenuhi
        L = M + 1
        n = np.arange(L) - M / 2
        hd = 2 * fc2 / fs * _sinc(2 * fc2 / fs * n) - 2 * fc1 / fs * _sinc(2 * fc1 / fs * n)
        h = hd * jendela_kaiser(L, beta)
        dB = 20 * np.log10(np.abs(respons_frekuensi(h, [1.0], f_uji, fs)) + 1e-15)
        riak = dB[lolos].max() - dB[lolos].min()
        redaman = -dB[henti].max()
        if riak <= Rp_dB and redaman >= As_dB:
            break
        M += 2
    info = dict(delta_p=dp, delta_s=ds, A_dB=A, beta=beta, orde_rumus=M0, orde=M, panjang=M + 1,
                fc1=fc1, fc2=fc2, riak_dB=riak, redaman_dB=redaman,
                delay_sampel=M / 2, delay_detik=M / 2 / fs)
    return h, info


def konvolusi_fir(x, h):
    """Filter FIR kausal: y[n] = Σ_{k=0}^{L-1} h[k]·x[n-k]  (x[n<0] = 0).
    Loop per koefisien; tiap iterasi menambahkan h[k]·x yang digeser k sampel."""
    x = np.asarray(x, float)
    N, L = len(x), len(h)
    y = np.zeros(N)
    for k in range(L):
        y[k:] += h[k] * x[:N - k]
    return y


def fir_kompensasi_delay(x, h):
    """Output FIR digeser maju sebesar delay grup (L-1)/2 -> sejajar dengan input.
    Input diberi ekor nol agar panjang output tetap N."""
    d = (len(h) - 1) // 2
    xp = np.concatenate([np.asarray(x, float), np.zeros(d)])
    return konvolusi_fir(xp, h)[d:]


# =============================================================================
# IIR Butterworth (Bagian 4)
# =============================================================================
def _prewarp(f, fs):
    return 2 * fs * math.tan(math.pi * f / fs)


def orde_butterworth(fp1, fp2, fs1, fs2, fs, Rp_dB, As_dB):
    """Orde prototipe low-pass minimum agar spesifikasi band-pass terpenuhi."""
    Wp1, Wp2, Ws1, Ws2 = (_prewarp(f, fs) for f in (fp1, fp2, fs1, fs2))
    W0sq, B = Wp1 * Wp2, Wp2 - Wp1
    lam = min(abs((W ** 2 - W0sq) / (B * W)) for W in (Ws1, Ws2))
    n = math.log10((10 ** (As_dB / 10) - 1) / (10 ** (Rp_dB / 10) - 1)) / (2 * math.log10(lam))
    return math.ceil(n), lam


def desain_iir_butter(f1, f2, fs, n, Rp_dB=None):
    """Butterworth band-pass digital, total orde 2n, dalam bentuk n seksi orde-2 (SOS).
    Langkah:
      1. Pre-warping tepi pita: Ω = 2fs·tan(πf/fs)
      2. Kutub prototipe LP: p_k = Ωc·e^{jπ(2k+n-1)/(2n)}, k=1..n
         (Ωc = 1 -> f1,f2 adalah titik -3 dB; jika Rp_dB diberi, Ωc diatur agar
          redaman di f1,f2 tepat Rp_dB)
      3. Transformasi LP->BP: s -> (s² + Ω0²)/(B·s)  => tiap kutub p menjadi 2 kutub
         akar s² - pB·s + Ω0² = 0 ; nol: n di s=0 dan n di s=∞
      4. Bilinear: z = (1 + s/2fs)/(1 - s/2fs)  => nol s=0 -> z=1, s=∞ -> z=-1
      5. Pasangkan kutub konjugat menjadi seksi: b = [1, 0, -1], a = [1, -(z1+z2), z1·z2]
      6. Normalisasi gain = 1 di frekuensi tengah."""
    W1, W2 = _prewarp(f1, fs), _prewarp(f2, fs)
    W0sq, B = W1 * W2, W2 - W1
    Wc = 1.0 if Rp_dB is None else (10 ** (Rp_dB / 10) - 1) ** (-1 / (2 * n))
    p_lp = [Wc * cmath.exp(1j * math.pi * (2 * k + n - 1) / (2 * n)) for k in range(1, n + 1)]
    p_bp = []
    for p in p_lp:
        akar = cmath.sqrt((p * B) ** 2 - 4 * W0sq)
        p_bp += [(p * B + akar) / 2, (p * B - akar) / 2]
    p_z = [(1 + s / (2 * fs)) / (1 - s / (2 * fs)) for s in p_bp]
    kompleks = sorted([z for z in p_z if z.imag > 1e-10], key=lambda z: z.real)
    riil = sorted([z.real for z in p_z if abs(z.imag) <= 1e-10])
    pasangan = [(z, z.conjugate()) for z in kompleks] + [(riil[i], riil[i + 1]) for i in range(0, len(riil), 2)]
    sos = []
    for z1, z2 in pasangan:
        a = np.array([1.0, -(z1 + z2).real, (z1 * z2).real])
        b = np.array([1.0, 0.0, -1.0])
        sos.append([b, a])
    w0 = 2 * math.atan(math.sqrt(W0sq) / (2 * fs))           # frekuensi tengah digital
    g = abs(respons_frekuensi_sos(sos, np.array([w0 * fs / (2 * math.pi)]), fs)[0])
    k = g ** (-1 / len(sos))                                   # gain dibagi rata ke tiap seksi
    for s in sos:
        s[0] = s[0] * k
    kutub = np.array([z for pr in pasangan for z in pr], dtype=complex)
    return sos, kutub


def filter_sos(sos, x):
    """Implementasi IIR kausal, kaskade seksi orde-2, Direct Form II Transposed:
       y[n]  = b0·x[n] + z1
       z1    = b1·x[n] - a1·y[n] + z2
       z2    = b2·x[n] - a2·y[n]"""
    y = [float(v) for v in x]
    for b, a in sos:
        b0, b1, b2 = b
        _, a1, a2 = a
        z1 = z2 = 0.0
        for i in range(len(y)):
            xn = y[i]
            yn = b0 * xn + z1
            z1 = b1 * xn - a1 * yn + z2
            z2 = b2 * xn - a2 * yn
            y[i] = yn
    return np.array(y)


def filtfilt_sos(sos, x, pad=None):
    """IIR fase-nol: filter maju, balik urutan, filter lagi, balik lagi.
    Ujung sinyal diperpanjang dengan refleksi ganjil untuk mengurangi transien."""
    x = np.asarray(x, float)
    pad = min(len(x) - 1, pad if pad else 3 * (2 * len(sos) + 1))
    kiri = 2 * x[0] - x[pad:0:-1]
    kanan = 2 * x[-1] - x[-2:-pad - 2:-1]
    xp = np.concatenate([kiri, x, kanan])
    y = filter_sos(sos, xp)
    y = filter_sos(sos, y[::-1])[::-1]
    return y[pad:pad + len(x)]


# =============================================================================
# ANALISIS RESPONS (dipakai untuk menilai filter)
# =============================================================================
def respons_frekuensi(b, a, f, fs):
    """H(e^jω) = Σ b_k e^{-jωk} / Σ a_k e^{-jωk},  ω = 2πf/fs."""
    w = 2 * np.pi * np.asarray(f) / fs
    num = sum(bk * np.exp(-1j * w * k) for k, bk in enumerate(b))
    den = sum(ak * np.exp(-1j * w * k) for k, ak in enumerate(a))
    return num / den


def respons_frekuensi_sos(sos, f, fs):
    H = np.ones(len(np.atleast_1d(f)), dtype=complex)
    for b, a in sos:
        H *= respons_frekuensi(b, a, f, fs)
    return H


def delay_grup(H, f, fs):
    """τ(f) = -dφ/dω (dalam sampel), ω = 2πf/fs, dihitung numerik dari fasa ter-unwrap."""
    w = 2 * np.pi * np.asarray(f) / fs
    ph = np.unwrap(np.angle(H))
    return -np.gradient(ph, w)
