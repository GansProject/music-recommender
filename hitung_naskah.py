import json, time, numpy as np, pandas as pd
import recommender as R
from recommender import MusicRecommender, FITUR
from evaluation import evaluasi

d = pd.read_csv('data/musik.csv')
out = {}
N = len(d); out['N'] = N
out['sumber'] = d.sumber.value_counts().to_dict()
out['artis_unik'] = int(d.artist.nunique())
out['genre'] = d.genre.value_counts().to_dict()
out['subgenre_unik'] = int(d.subgenre.nunique())
out['tahun'] = [int(d.year.min()), int(d.year.max()), int(d.year.isna().sum())]
out['pipeline'] = open('data/ringkasan_pipeline.txt').read()
ft = {}
for f in FITUR:
    ft[f] = [d[f].mean(), d[f].std(), d[f].min(), d[f].max()]
out['fitur'] = ft
gen = d.genre.to_numpy(); sub = d.subgenre.to_numpy()
vc = d.genre.value_counts(); out['acak_genre_analitik'] = float(((vc*(vc-1)).sum())/(N*(N-1)))
vs = d.subgenre.value_counts(); out['acak_sub_analitik'] = float(((vs*(vs-1)).sum())/(N*(N-1)))

rec = MusicRecommender(d)
ev = evaluasi(rec, n_query=1500, seed=42)
out['eval'] = ev.round(5).to_dict('records')

# CI bootstrap + per-genre, memakai query yang sama (seed 42)
rng = np.random.default_rng(42); q = rng.choice(N, 1500, replace=False)
def per_query(k, cap=0):
    g = []; s = []
    for i in q:
        idx = rec.top_indeks(rec.Zn[i], k, exclude=[i], max_per_artis=cap)[0]
        g.append((gen[idx] == gen[i]).mean()); s.append((sub[idx] == sub[i]).mean())
    return np.array(g), np.array(s)
def ci(a, B=2000, seed=1):
    r = np.random.default_rng(seed); m = [a[r.integers(0, len(a), len(a))].mean() for _ in range(B)]
    return [float(a.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
res = {}
for k in (5, 10, 20):
    g, s = per_query(k)
    res[k] = {'genre': ci(g), 'sub': ci(s)}
    if k == 10:
        qg = gen[q]
        out['per_genre10'] = {x: [int((qg == x).sum()), float(g[qg == x].mean()), float(s[qg == x].mean())] for x in sorted(set(qg))}
out['ci'] = res

# ablasi prapemrosesan (query sama, k=10, model murni)
def eval_variant(rc):
    g = s = 0
    for i in q:
        idx = rc.top_indeks(rc.Zn[i], 10, exclude=[i])[0]
        g += (gen[idx] == gen[i]).mean(); s += (sub[idx] == sub[i]).mean()
    return [g/len(q), s/len(q)]
saved = list(R.MIRING)
R.MIRING[:] = []
a0 = eval_variant(MusicRecommender(d, bobot={}))      # z-score saja
a2 = None
R.MIRING[:] = saved
a1 = eval_variant(MusicRecommender(d, bobot={}))      # + log fitur miring
a2 = eval_variant(rec)                                 # + bobot (final)
out['ablasi'] = {'zscore': a0, 'log': a1, 'final': a2}

# analisis lagu Indonesia sebagai acuan
ind = np.flatnonzero(d.genre.to_numpy() == 'indonesia')
tg = 0; ts = 0; fs = 0; rs = 0
for i in ind:
    idx = rec.top_indeks(rec.Zn[i], 10, exclude=[i])[0]
    tg += (gen[idx] == 'indonesia').mean()
    idf = rec.top_indeks(rec.Zn[i], 10, exclude=[i], genre=['indonesia'])[0]
    fs += (sub[idf] == sub[i]).mean()
out['indonesia'] = {'n': len(ind), 'p_genre_tanpa_filter': tg/len(ind), 'acak_genre': len(ind)/N,
                    'p_sub_dengan_filter': fs/len(ind)}
isub = d.subgenre.to_numpy()[ind]; vsi = pd.Series(isub).value_counts()
out['indonesia']['acak_sub_dalam_indonesia'] = float((vsi*(vsi-1)).sum()/(len(ind)*(len(ind)-1)))
out['indonesia']['subgenre_top'] = vsi.head(6).to_dict()

# waktu komputasi
rq = np.random.default_rng(42).choice(N, 200, replace=False)
def waktu(**kw):
    t = []
    for i in rq:
        v = rec.Zn[i]; t0 = time.perf_counter(); rec.top_indeks(v, 10, exclude=[i], **kw); t.append((time.perf_counter()-t0)*1000)
    return [float(np.median(t)), float(np.percentile(t, 95))]
out['waktu_model'] = waktu()
out['waktu_app'] = waktu(max_per_artis=2, bobot_pop=0.3)
t = []
for i in rq:
    t0 = time.perf_counter(); rec.rekomendasi(rec.vektor_lagu([i]), 10, exclude=[i], max_per_artis=2, bobot_pop=0.3); t.append((time.perf_counter()-t0)*1000)
out['waktu_df'] = [float(np.median(t)), float(np.percentile(t, 95))]

# contoh keluaran
j = d.index[(d.title == 'To the Bone') & (d.artist == 'Pamungkas')]
out['contoh_idx'] = [int(x) for x in j]
if len(j):
    h = rec.rekomendasi(rec.vektor_lagu([j[0]]), 5, exclude=[j[0]])
    out['contoh'] = h[['title', 'artist', 'genre', 'subgenre', 'year', 'kemiripan', 'kecocokan']].reset_index().to_dict('records')
    out['contoh_ref'] = d.loc[j[0], ['title', 'artist', 'genre', 'subgenre', 'year']].to_dict()
json.dump(out, open('angka_naskah.json', 'w'), ensure_ascii=False, indent=1, default=str)
print('selesai')
