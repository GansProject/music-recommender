"""Mesin rekomendasi musik: content-based filtering (cosine similarity).

Alur: fitur audio -> transformasi log (fitur miring) -> z-score -> bobot fitur
-> normalisasi L2. Setelah itu cosine similarity cukup berupa perkalian matriks.
"""
import numpy as np
import pandas as pd

FITUR = ["danceability", "energy", "loudness", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo"]
# fitur yang sangat miring ke kiri -> diredam dengan log1p
MIRING = ["speechiness", "acousticness", "instrumentalness", "liveness"]
# bobot hasil tuning (600 query latih, diuji pada 1500 query lain); sisanya 1.0
BOBOT = {"danceability": 1.5, "tempo": 1.5, "liveness": 0.5}
TAMPIL = ["title", "artist", "genre", "subgenre", "year", "popularity", "track_id"]


class MusicRecommender:
    def __init__(self, df, bobot=None):
        self.df = df.reset_index(drop=True)
        self.w = np.array([(BOBOT if bobot is None else bobot).get(f, 1.0) for f in FITUR])
        x = self._log(self.df[FITUR].to_numpy(float))
        self.mu = x.mean(axis=0)
        sd = x.std(axis=0)
        self.sd = np.where(sd == 0, 1, sd)
        self.Z = ((x - self.mu) / self.sd * self.w).astype(np.float32)
        self.Zn = self.Z / np.maximum(np.linalg.norm(self.Z, axis=1, keepdims=True), 1e-9)
        self.pop = self.df["popularity"].fillna(0).to_numpy(float) / 100
        self.artis = self.df["artist"].astype(str).to_numpy()
        self._peta = {t: i for i, t in enumerate(self.df["track_id"].astype(str))}
        self._teks = (self.df["title"].astype(str) + " " + self.df["artist"].astype(str)).str.lower()

    @staticmethod
    def _log(x):
        x = x.copy()
        for f in MIRING:
            j = FITUR.index(f)
            x[:, j] = np.log1p(x[:, j] * 20)
        return x

    # ---------- membuat vektor query ----------
    def vektor_lagu(self, indeks):
        """Selera pengguna = rata-rata vektor satu atau beberapa lagu favorit."""
        v = self.Zn[list(indeks)].mean(axis=0)
        return v / max(np.linalg.norm(v), 1e-9)

    def vektor_genre(self, genre, subgenre=None):
        """Profil audio khas sebuah genre (atau subgenre) = rata-rata vektor lagunya."""
        m = (self.df["genre"] == genre).to_numpy()
        if subgenre:
            m = m & (self.df["subgenre"] == subgenre).to_numpy()
        v = self.Zn[m].mean(axis=0)
        return v / max(np.linalg.norm(v), 1e-9)

    def vektor_mood(self, target):
        """target: dict nilai asli, mis. {'energy': .8, 'valence': .9}. Fitur lain netral."""
        x = np.array([[target.get(f, np.nan) for f in FITUR]], float)
        ada = ~np.isnan(x)
        z = (self._log(np.nan_to_num(x)) - self.mu) / self.sd * self.w
        z[~ada] = 0
        v = z[0]
        return v / max(np.linalg.norm(v), 1e-9)

    def indeks_dari_ids(self, ids):
        """Ubah daftar track_id (mis. dari CSV favorit) menjadi indeks baris."""
        return [self._peta[t] for t in map(str, ids) if t in self._peta]

    # ---------- pencarian ----------
    def cari(self, q, limit=50):
        q = q.strip().lower()
        if not q:
            return self.df.iloc[0:0]
        m = self._teks.str.contains(q, regex=False)
        return self.df[m].sort_values("popularity", ascending=False).head(limit)

    # ---------- rekomendasi ----------
    def top_indeks(self, vec, n=10, exclude=(), genre=None, subgenre=None, tahun=None,
                   max_per_artis=0, bobot_pop=0.0, acak=None):
        sim = self.Zn @ (vec / max(np.linalg.norm(vec), 1e-9)).astype(np.float32)
        ok = np.ones(len(sim), bool)
        if genre:
            ok &= self.df["genre"].isin(genre).to_numpy()
        if subgenre:
            ok &= (self.df["subgenre"] == subgenre).to_numpy()
        if tahun:
            th = self.df["year"]
            ok &= (((th >= tahun[0]) & (th <= tahun[1])) | th.isna()).to_numpy()   # lagu tanpa tahun tetap tampil
        ok[list(exclude)] = False
        cand = np.flatnonzero(ok)
        if len(cand) == 0:
            return np.array([], int), np.array([])
        kandidat = cand[np.argsort(-sim[cand])[:max(300, n * 20)]]
        if bobot_pop > 0:   # re-rank: campur kemiripan (dinormalkan) dengan popularitas
            c = sim[kandidat]
            cn = (c - c.min()) / (c.max() - c.min() + 1e-9)
            kandidat = kandidat[np.argsort(-((1 - bobot_pop) * cn + bobot_pop * self.pop[kandidat]))]
        if acak is not None:   # "acak lagi": ambil acak dari kumpulan teratas agar hasil bervariasi
            kandidat = np.random.default_rng(acak).permutation(kandidat[:max(n * 5, 50)])
        pilih, hitung = [], {}
        for j in kandidat:
            a = self.artis[j]
            if max_per_artis and hitung.get(a, 0) >= max_per_artis:
                continue
            pilih.append(j)
            hitung[a] = hitung.get(a, 0) + 1
            if len(pilih) == n:
                break
        pilih = np.array(pilih, int)
        pilih = pilih[np.argsort(-sim[pilih], kind="stable")]   # tampilkan dari kecocokan tertinggi
        return pilih, sim[pilih]

    def rekomendasi(self, vec, n=10, **kw):
        idx, sim = self.top_indeks(vec, n, **kw)
        out = self.df.iloc[idx][TAMPIL].copy()
        out["kemiripan"] = sim.round(4)
        out["kecocokan"] = (np.clip(sim, 0, 1) * 100).round().astype(int)   # 0-100%, untuk tampilan
        out.index.name = "indeks"
        return out
