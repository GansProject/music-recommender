"""Evaluasi sistem rekomendasi (offline).

Tidak ada data pengguna, sehingga relevansi didekati dengan label katalog:
sebuah rekomendasi dianggap relevan jika genre (atau subgenre) sama dengan lagu acuan.
Fitur genre TIDAK dipakai model, jadi pengukuran ini tidak melingkar.
Pembanding hanya baseline sederhana (acak dan terpopuler), bukan algoritma lain.
"""
import numpy as np
import pandas as pd


def _skor(hasil, q, gen, sub, art, pop, n_katalog, k):
    g = s = u = 0.0
    semua, pops = set(), []
    for i, idx in zip(q, hasil):
        idx = idx[:k]
        g += (gen[idx] == gen[i]).mean()
        s += (sub[idx] == sub[i]).mean()
        u += len(set(art[idx])) / k
        semua.update(idx.tolist())
        pops.append(pop[idx].mean())
    n = len(q)
    return {"genre@k": g / n, "subgenre@k": s / n, "keragaman_artis": u / n,
            "cakupan_katalog": len(semua) / n_katalog, "popularitas_rata2": float(np.mean(pops))}


def evaluasi(rec, ks=(5, 10, 20), n_query=1500, seed=42):
    df = rec.df
    rng = np.random.default_rng(seed)
    q = rng.choice(len(df), min(n_query, len(df)), replace=False)
    gen, sub = df["genre"].to_numpy(), df["subgenre"].to_numpy()
    art, pop = rec.artis, df["popularity"].fillna(0).to_numpy(float)
    kmax = max(ks)

    model = [rec.top_indeks(rec.Zn[i], kmax, exclude=[i])[0] for i in q]                 # model murni
    app = [rec.top_indeks(rec.Zn[i], kmax, exclude=[i], max_per_artis=2)[0] for i in q]  # setelan aplikasi
    acak = []
    for i in q:
        r = rng.choice(len(df), kmax + 1, replace=False)
        acak.append(r[r != i][:kmax])
    populer_urut = np.argsort(-pop, kind="stable")
    populer = [populer_urut[populer_urut != i][:kmax] for i in q]

    baris = []
    for nama, h in (("Cosine (model)", model), ("Cosine + maks 2 lagu/artis", app),
                    ("Baseline acak", acak), ("Baseline terpopuler", populer)):
        for k in ks:
            baris.append({"metode": nama, "k": k, **_skor(h, q, gen, sub, art, pop, len(df), k)})
    out = pd.DataFrame(baris)
    out.attrs["n_query"] = len(q)
    return out
