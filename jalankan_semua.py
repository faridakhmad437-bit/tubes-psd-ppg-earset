"""Menjalankan Bagian 1–4 berurutan dan menyimpan seluruh keluaran teks ke output/log_hasil.txt."""
import sys
import time
import io as _io
import contextlib
import config as C
import bagian1_akuisisi, bagian2_dft, bagian3_fft, bagian4_filter


class Tee(_io.TextIOBase):
    def __init__(self, *s):
        self.s = s

    def write(self, x):
        for s in self.s:
            s.write(x)
        return len(x)

    def flush(self):
        for s in self.s:
            s.flush()


if __name__ == "__main__":
    import os
    os.makedirs(C.OUT, exist_ok=True)
    with open(os.path.join(C.OUT, "log_hasil.txt"), "w", encoding="utf-8") as fh:
        with contextlib.redirect_stdout(Tee(sys.stdout, fh)):
            for modul in (bagian1_akuisisi, bagian2_dft, bagian3_fft, bagian4_filter):
                t0 = time.time()
                modul.main()
                print(f"\n({modul.__name__} selesai dalam {time.time() - t0:.0f} s)\n")
