"""Pencarian bobot fitur (penelusuran koordinat) yang dipakai pada recommender.BOBOT.

Prosedur (sesuai naskah, Subbab 2.3):
  - 600 lagu acuan latih (seed 7, hanya sumber Spotify) dan 1.500 lagu acuan uji lain (seed 7, terpisah dari latih)
  - skor = rata-rata Precision@10 genre dan subgenre
  - tiap fitur dicoba bernilai 0,25; 0,5; 1,5; 2,0 (lainnya tetap); diterima bila skor latih naik > 0,002
  - dua putaran

Jalankan: python tuning_bobot.py
"""
import numpy as np
import pandas as pd

from recommender import FITUR, MusicRecommender

d = pd.read_csv("data/musik.csv")
rec = MusicRecommender(d, bobot={})            # transformasi log + z-score, bobot 1,0
Z0 = rec.Z.astype(np.float64)
gen, sub = d["genre"].to_numpy(), d["subgenre"].to_numpy()
spot = np.flatnonzero(d["sumber"].to_numpy() == "spotify")
rng = np.random.default_rng(7)
latih = rng.choice(spot, 600, replace=False)
uji = rng.choice(np.setdiff1d(spot, latih), 1500, replace=False)


def skor(w, Q):
    Z = Z0 * w
    Zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
    p = 0.0
    for i in Q:
        s = Zn @ Zn[i]; s[i] = -9
        top = np.argpartition(-s, 10)[:10]
        p += (sub[top] == sub[i]).mean() + (gen[top] == gen[i]).mean()
    return p / len(Q) / 2


w = np.ones(len(FITUR)); terbaik = skor(w, latih)
for putaran in range(2):
    for j in range(len(FITUR)):
        for v in (0.25, 0.5, 1.5, 2.0):
            w2 = w.copy(); w2[j] = v
            sc = skor(w2, latih)
            if sc > terbaik + 0.002:
                terbaik, w = sc, w2
    print(f"putaran {putaran + 1}: skor latih {terbaik:.4f}", {f: float(x) for f, x in zip(FITUR, w) if x != 1})
print(f"uji, bobot sama   : {skor(np.ones(len(FITUR)), uji):.4f}")
print(f"uji, bobot hasil  : {skor(w, uji):.4f}")
