"""Ukur waktu komputasi rekomendasi + catat spesifikasi komputer (untuk Subbab 3.1 naskah).

Prosedur sama dengan naskah: 200 lagu acuan acak (seed 42), N = 10, setelah 20 kali pemanasan.
Jalankan dari folder proyek:  python ukur_waktu.py
Salin seluruh blok antara garis "SALIN" ke naskah / kirim ke asisten.
"""
import os
import platform
import subprocess
import sys
import time
from importlib import metadata

import numpy as np
import pandas as pd

from recommender import MusicRecommender


def jalankan(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20, shell=False).stdout.strip()
    except Exception:
        return ""


def spesifikasi():
    cpu, ram = "", ""
    if sys.platform.startswith("win"):
        ps = ["powershell", "-NoProfile", "-Command"]
        cpu = jalankan(ps + ["(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"])
        b = jalankan(ps + ["(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"])
        ram = f"{int(b) / 1024 ** 3:.1f}" if b.isdigit() else ""
    elif os.path.exists("/proc/cpuinfo"):
        for baris in open("/proc/cpuinfo"):
            if baris.startswith("model name"):
                cpu = baris.split(":", 1)[1].strip(); break
        for baris in open("/proc/meminfo"):
            if baris.startswith("MemTotal"):
                ram = f"{int(baris.split()[1]) / 1024 ** 2:.1f}"; break
    return (cpu or platform.processor() or "tidak terdeteksi"), (ram or "tidak terdeteksi")


def ver(paket):
    try:
        return metadata.version(paket)
    except metadata.PackageNotFoundError:
        return "-"


d = pd.read_csv("data/musik.csv")
rec = MusicRecommender(d)
N = len(d)
q = np.random.default_rng(42).choice(N, 200, replace=False)


def ukur(fungsi):
    for i in q[:20]:
        fungsi(i)                                     # pemanasan
    t = []
    for i in q:
        t0 = time.perf_counter(); fungsi(i); t.append((time.perf_counter() - t0) * 1000)
    return np.median(t), np.percentile(t, 95)


inti = ukur(lambda i: rec.top_indeks(rec.Zn[i], 10, exclude=[i]))
app = ukur(lambda i: rec.top_indeks(rec.Zn[i], 10, exclude=[i], max_per_artis=2, bobot_pop=0.3))
tabel = ukur(lambda i: rec.rekomendasi(rec.vektor_lagu([i]), 10, exclude=[i], max_per_artis=2, bobot_pop=0.3))
cpu, ram = spesifikasi()
f = lambda x: f"{x:.2f}".replace(".", ",")
print("=" * 20, "SALIN MULAI", "=" * 20)
print(f"Prosesor : {cpu}")
print(f"RAM      : {ram} GB")
print(f"Sistem   : {platform.system()} {platform.release()} ({platform.version()})")
print(f"Python   : {platform.python_version()} | pandas {ver('pandas')} | numpy {ver('numpy')} | streamlit {ver('streamlit')}")
print(f"Jumlah lagu: {N}")
print(f"Fungsi inti            : median {f(inti[0])} ms, persentil ke-95 {f(inti[1])} ms")
print(f"Pengaturan dashboard   : median {f(app[0])} ms, persentil ke-95 {f(app[1])} ms")
print(f"Dengan tabel hasil     : median {f(tabel[0])} ms, persentil ke-95 {f(tabel[1])} ms")
print("=" * 20, "SALIN SELESAI", "=" * 19)
