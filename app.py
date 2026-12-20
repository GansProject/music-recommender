"""Dashboard Streamlit: Sistem Rekomendasi Musik (Tugas Big Data).
Jalankan: streamlit run app.py
"""
import base64
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components

from build_dataset import bangun
from evaluation import evaluasi
from recommender import FITUR, MusicRecommender

ROOT = Path(__file__).parent
ASET = ROOT / "assets"
st.set_page_config(page_title="Music Recommender", page_icon=Image.open(ASET / "logo_ikon.png"), layout="wide")

WARNA = {"edm": "#8b5cf6", "rap": "#f59e0b", "r&b": "#ec4899", "pop": "#06b6d4",
         "latin": "#ef4444", "rock": "#22c55e", "indonesia": "#dc2626"}
NAMA_GENRE = {"edm": "EDM", "r&b": "R&B"}
# nama ramah, satuan, penjelasan
FITUR_INFO = {
    "danceability": ("Danceability", "%", "Seberapa enak dipakai berdansa (ritme stabil, beat jelas)."),
    "energy": ("Energi", "%", "Intensitas dan keramaian lagu. Tinggi = cepat, keras, bertenaga."),
    "valence": ("Keceriaan", "%", "Suasana lagu. Rendah = sedih/galau, tinggi = ceria/bahagia."),
    "acousticness": ("Akustik", "%", "Seberapa akustik (gitar, piano) dibanding elektronik."),
    "speechiness": ("Ucapan", "%", "Banyaknya kata yang diucapkan. Rap/podcast tinggi."),
    "instrumentalness": ("Instrumental", "%", "Kemungkinan lagu tanpa vokal."),
    "liveness": ("Nuansa live", "%", "Kemungkinan direkam langsung di depan penonton."),
    "loudness": ("Kenyaringan", "dB", "Rata-rata volume. Makin mendekati 0 dB makin keras."),
    "tempo": ("Tempo", "BPM", "Kecepatan lagu (ketukan per menit)."),
}
PRESET = {"Santai": (30, 60, 40, 60, 90), "Semangat": (90, 70, 70, 10, 140),
          "Galau": (30, 15, 40, 60, 85), "Pesta": (85, 80, 85, 10, 124)}


def nama_genre(g):
    return NAMA_GENRE.get(g, g.title())


@st.cache_resource
def logo_b64():
    return base64.b64encode((ASET / "logo_gelap.png").read_bytes()).decode()


st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');
:root{--bg:#0b0c0e;--s1:#131417;--s2:#191b1f;--line:rgba(255,255,255,.07);--tx:#f2f3f5;--mut:#8b8f98;--ac:#1fc16b}
.stApp,.stApp p,.stApp label,.stApp li,.stApp td,.stApp th,.stApp button,.stApp input,.stApp textarea{font-family:'Inter',system-ui,sans-serif}
.stApp h2,.stApp h3{font-family:'Playfair Display',Georgia,serif;font-weight:600;letter-spacing:.2px}
.stApp{background:var(--bg)}
[data-testid="stSidebar"]{background:#08090b;border-right:1px solid var(--line)}
[data-testid="stDecoration"],footer{display:none}
.block-container{padding-top:2.6rem;max-width:1180px}
/* hero */
.hero{background:radial-gradient(800px 240px at 100% 0%,rgba(31,193,107,.16),transparent 60%),var(--s1);
 border:1px solid var(--line);border-radius:18px;padding:28px 34px;margin-bottom:22px}
.hero .eyebrow{font-size:11px;letter-spacing:.2em;text-transform:uppercase;color:var(--ac);font-weight:600}
.hero .judul{font-family:'Playfair Display',Georgia,serif;font-size:38px;font-weight:600;color:var(--tx);line-height:1.15;margin-top:8px}
.hero .ket{margin-top:8px;color:var(--mut);font-size:15px}
/* kartu statistik */
.kartu{display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:12px;margin:10px 0 22px}
.kartu div{background:var(--s1);border:1px solid var(--line);border-radius:14px;padding:16px 18px}
.kartu span{color:var(--mut);font-size:11px;letter-spacing:.12em;text-transform:uppercase}
.kartu b{display:block;font-size:24px;color:var(--tx);font-weight:600;margin-top:4px;white-space:nowrap}
/* baris lagu */
.baris{display:flex;align-items:center;gap:16px;background:var(--s1);border:1px solid var(--line);border-radius:14px;padding:13px 18px;margin-bottom:8px;transition:.15s}
.baris:hover{background:var(--s2);border-color:rgba(31,193,107,.45)}
.no{width:26px;color:#5d616a;font-size:13px;font-variant-numeric:tabular-nums}
.nama{flex:1;min-width:0;color:var(--tx);font-weight:600;font-size:15.5px}
.sub{color:var(--mut);font-size:13px;font-weight:400;margin-top:1px}
.tags{margin-top:8px;display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.tag{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--line);background:rgba(255,255,255,.03);color:#c9ccd2;border-radius:999px;padding:2px 10px;font-size:11.5px;font-weight:500}
.tag i{width:7px;height:7px;border-radius:50%;display:inline-block}
.stat{font-size:11.5px;color:#d7d9de;font-weight:500;padding:0 4px}
.stat em{font-style:normal;color:#6f737c;margin-right:5px;font-weight:400}
.skor{text-align:right;min-width:92px}
.skor b{display:block;color:var(--ac);font-size:25px;font-weight:600;line-height:1.1}
.skor span{color:var(--mut);font-size:10.5px;letter-spacing:.1em;text-transform:uppercase}
.bar{height:3px;background:rgba(255,255,255,.09);border-radius:2px;overflow:hidden;margin-top:6px}.bar i{display:block;height:100%;background:var(--ac)}
.lbl{width:260px;color:#d7d9de;font-size:14px}.nilai{width:90px;text-align:right;color:var(--ac);font-weight:600}
.pill{display:flex;justify-content:space-between;align-items:center;border:1px solid var(--line);background:var(--s1);border-radius:12px;padding:10px 14px;color:var(--mut);font-size:13px}
.pill b{color:var(--tx);font-size:16px}
.logo{padding:6px 4px 16px}.logo img{width:100%;max-width:236px;display:block}
.catatan{border:1px dashed rgba(255,255,255,.14);border-radius:12px;padding:14px 18px;color:var(--mut);font-size:14px;margin:8px 0}
/* tombol */
.stApp button[data-testid="stBaseButton-secondary"]{border-radius:10px;border:1px solid rgba(255,255,255,.13);background:transparent;color:#e6e8ec;font-weight:500;transition:.15s}
.stApp button[data-testid="stBaseButton-secondary"]:hover{border-color:var(--ac);color:#fff;background:rgba(31,193,107,.08)}
.stApp button[data-testid="stBaseButton-primary"]{border-radius:10px;background:var(--ac);border:1px solid var(--ac);color:#04140a;font-weight:600}
.stApp button[data-testid="stBaseButton-primary"]:hover{background:#26d67a;border-color:#26d67a;color:#04140a}
[data-baseweb="tab-list"]{gap:6px}[data-baseweb="tab"]{font-weight:500}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:12px;background:var(--s1)}
</style>""", unsafe_allow_html=True)


def html(x):
    st.markdown(x, unsafe_allow_html=True)


def catatan(teks):
    html(f'<div class="catatan">{escape(teks)}</div>')


def hero(judul, ket, eyebrow):
    html(f'<div class="hero"><div class="eyebrow">{eyebrow}</div><div class="judul">{judul}</div>'
         f'<div class="ket">{ket}</div></div>')


@st.cache_resource
def muat():
    path = ROOT / "data" / "musik.csv"
    if not path.exists():
        with st.spinner("Membangun dataset (pertama kali, butuh internet)..."):
            bangun()
    return MusicRecommender(pd.read_csv(path))


rec = muat()
df = rec.df


def player(track_id):
    url = f"https://open.spotify.com/embed/track/{track_id}?utm_source=generator&theme=0"
    (st.iframe if hasattr(st, "iframe") else components.iframe)(url, height=152)


ss = st.session_state
ss.setdefault("favorit", [])
ss.setdefault("putar", None)
ss.setdefault("genre_aktif", None)
ss.setdefault("seed", None)
ss.setdefault("mood_aktif", False)
ss.setdefault("fav_aktif", False)
for k, v in zip(("m_energy", "m_valence", "m_dance", "m_acou", "m_tempo"), (80, 70, 70, 20, 120)):
    ss.setdefault(k, v)


def toggle_fav(j):
    if j in ss.favorit:
        ss.favorit.remove(j)
    else:
        ss.favorit.append(j)


def toggle_putar(kunci):
    ss.putar = None if ss.putar == kunci else kunci


def pilih_genre(g):
    ss.genre_aktif, ss.seed, ss.sub, ss.putar = g, None, "Semua", None


def acak_lagi():
    ss.seed, ss.putar = int(np.random.randint(1_000_000_000)), None


def terapkan_preset(p):
    ss.m_energy, ss.m_valence, ss.m_dance, ss.m_acou, ss.m_tempo = p
    ss.mood_aktif, ss.putar = True, None


def impor_favorit():
    f = ss.get("unggah")
    if f is None:
        return
    try:
        ids = pd.read_csv(f)["track_id"].dropna().astype(str).tolist()
    except Exception:
        ss.pesan_impor = ("error", "File tidak dikenali. Gunakan file CSV hasil tombol Unduh favorit.")
        return
    baru = [j for j in rec.indeks_dari_ids(ids) if j not in ss.favorit]
    ss.favorit.extend(baru)
    ss.pesan_impor = ("ok", f"{len(baru)} lagu ditambahkan ke favorit.")


def baris(j, kunci, no=None, skor=None):
    """Satu lagu: info + kecocokan (%) + tombol Putar + tombol Favorit."""
    r = df.loc[j]
    thn = "" if pd.isna(r["year"]) else f" · {int(r['year'])}"
    warna = WARNA.get(r["genre"], "#777")
    tags = (f'<span class="tag"><i style="background:{warna}"></i>{escape(nama_genre(r["genre"]))}</span>'
            f'<span class="tag">{escape(r["subgenre"])}</span>'
            f'<span class="stat"><em>Energi</em>{r["energy"]*100:.0f}%</span>'
            f'<span class="stat"><em>Ceria</em>{r["valence"]*100:.0f}%</span>'
            f'<span class="stat"><em>Dance</em>{r["danceability"]*100:.0f}%</span>'
            f'<span class="stat"><em>Tempo</em>{r["tempo"]:.0f} BPM</span>')
    blok_skor = ("" if skor is None else
                 f'<div class="skor"><b>{skor}%</b><span>kecocokan</span>'
                 f'<div class="bar"><i style="width:{skor}%"></i></div></div>')
    nomor = f"{no:02d}" if no else ""
    c1, c2, c3 = st.columns([6.2, 1.3, 1.7], vertical_alignment="center")
    c1.markdown(f'<div class="baris"><span class="no">{nomor}</span><div class="nama">{escape(str(r["title"]))}'
                f'<div class="sub">{escape(str(r["artist"]))}{thn}</div><div class="tags">{tags}</div></div>'
                f'{blok_skor}</div>', unsafe_allow_html=True)
    id_putar = f"{kunci}:{j}"
    sedang = ss.putar == id_putar
    c2.button("Tutup" if sedang else "Putar", key=f"p_{kunci}_{j}", on_click=toggle_putar, args=(id_putar,),
              icon=":material/stop:" if sedang else ":material/play_arrow:", width="stretch")
    tersimpan = j in ss.favorit
    c3.button("Tersimpan" if tersimpan else "Favorit", key=f"f_{kunci}_{j}", on_click=toggle_fav, args=(j,),
              icon=":material/favorite:" if tersimpan else ":material/favorite_border:", width="stretch",
              help="Klik untuk menghapus dari favorit" if tersimpan else "Simpan ke favorit")
    if sedang:
        player(r["track_id"])


def daftar(hasil, kunci):
    if hasil.empty:
        st.warning("Tidak ada lagu yang cocok dengan pengaturan. Longgarkan pengaturan di sidebar.")
    for no, (j, r) in enumerate(hasil.iterrows(), 1):
        baris(j, kunci, no, int(r["kecocokan"]))


# ---------------- sidebar ----------------
st.sidebar.markdown(f'<div class="logo"><img src="data:image/png;base64,{logo_b64()}" alt="Music Recommender"></div>',
                    unsafe_allow_html=True)
menu = st.sidebar.radio("Menu", ["Rekomendasi", "Dataset Big Data", "Evaluasi", "Panduan"],
                        label_visibility="collapsed")
st.sidebar.caption("Content-based filtering · cosine similarity · 9 fitur audio")
st.sidebar.markdown(f'<div class="pill">Favorit tersimpan <b>{len(ss.favorit)}</b></div>', unsafe_allow_html=True)

if menu == "Rekomendasi":
    hero("Rekomendasi Musik", "Pilih genre atau suasana, dengarkan, lalu simpan lagu yang kamu suka.",
         "Temukan musik berikutnya")
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Pengaturan**")
    n = st.sidebar.selectbox("Jumlah rekomendasi", [5, 10, 20], index=1, key="n")
    th_min, th_max = int(df["year"].min()), int(df["year"].max())
    tahun = st.sidebar.slider("Tahun rilis", th_min, th_max, (th_min, th_max), key="tahun")
    pop = st.sidebar.slider("Prioritaskan lagu populer", 0, 50, 30, 5, format="%d%%", key="pop",
                            help="0% = murni berdasarkan kemiripan audio. Makin besar, lagu populer makin diutamakan.")
    per_artis = st.sidebar.slider("Maks. lagu per artis", 1, 5, 2, key="per_artis",
                                  help="Agar daftar tidak dipenuhi satu artis saja.")
    kw = dict(n=n, tahun=tahun if tahun != (th_min, th_max) else None, max_per_artis=per_artis,
              bobot_pop=pop / 100)

    with st.expander("Cara membaca halaman ini"):
        st.markdown("1. **Pilih** genre atau mood.  2. **Dengarkan** dengan tombol Putar.  "
                    "3. **Simpan** yang kamu suka dengan tombol Favorit.\n\n"
                    "**Kecocokan 95%** artinya karakter audio lagu itu 95% mirip dengan profil yang dicari "
                    "(100% = identik). Label Energi, Ceria, Dance, dan Tempo menunjukkan sifat lagunya.")

    t1, t2, t3 = st.tabs(["Pilih genre", "Pilih mood", "Favorit saya"])

    # ----- tab 1: klik genre, langsung muncul banyak lagu -----
    with t1:
        st.caption("Tekan salah satu genre, sistem langsung menampilkan lagu yang paling khas dari genre itu.")
        genres = df["genre"].value_counts().index.tolist()
        for kol, g in zip(st.columns(len(genres)), genres):
            kol.button(nama_genre(g), key=f"g_{g}", on_click=pilih_genre, args=(g,),
                       width="stretch", type="primary" if ss.genre_aktif == g else "secondary")
        if ss.genre_aktif:
            g = ss.genre_aktif
            subs = ["Semua"] + sorted(df.loc[df["genre"] == g, "subgenre"].unique())
            a, b = st.columns([2, 1], vertical_alignment="bottom")
            a.selectbox("Subgenre (opsional)", subs, key="sub")
            b.button("Acak lagi", key="acak", on_click=acak_lagi, icon=":material/shuffle:", width="stretch")
            sub = None if ss.sub == "Semua" else ss.sub
            st.subheader(f"Rekomendasi {nama_genre(g)}" + (f" · {sub}" if sub else ""))
            daftar(rec.rekomendasi(rec.vektor_genre(g, sub), genre=[g], subgenre=sub, acak=ss.seed, **kw), "genre")
        else:
            catatan("Pilih genre di atas untuk memulai.")

    # ----- tab 2: mood -----
    with t2:
        st.caption("Pilih suasana siap pakai, atau atur sendiri penggesernya lalu tekan Rekomendasikan.")
        for i, (kol, (nama, p)) in enumerate(zip(st.columns(len(PRESET)), PRESET.items())):
            kol.button(nama, key=f"preset_{i}", on_click=terapkan_preset, args=(p,), width="stretch")
        a, b, c = st.columns(3)
        energi = a.slider("Energi", 0, 100, format="%d%%", key="m_energy")
        ceria = a.slider("Keceriaan", 0, 100, format="%d%%", key="m_valence")
        dance = b.slider("Danceability", 0, 100, format="%d%%", key="m_dance")
        akustik = b.slider("Akustik", 0, 100, format="%d%%", key="m_acou")
        tempo = c.slider("Tempo (BPM)", 60, 200, key="m_tempo")
        c.button("Rekomendasikan", key="mood_klik", type="primary", width="stretch", icon=":material/auto_awesome:",
                 on_click=lambda: ss.update(mood_aktif=True, putar=None))
        if ss.mood_aktif:
            target = {"energy": energi / 100, "valence": ceria / 100, "danceability": dance / 100,
                      "acousticness": akustik / 100, "tempo": float(tempo)}
            st.subheader("Lagu yang cocok dengan suasana ini")
            daftar(rec.rekomendasi(rec.vektor_mood(target), **kw), "mood")

    # ----- tab 3: favorit -----
    with t3:
        with st.expander("Tahu judul atau artisnya? Cari lalu tambahkan ke favorit"):
            q = st.text_input("Judul atau artis", key="cari", placeholder="mis. Dance Monkey")
            if q:
                hit = rec.cari(q, limit=8)
                if hit.empty:
                    catatan("Lagu tidak ditemukan.")
                for j in hit.index:
                    baris(j, "cari")
        if not ss.favorit:
            catatan("Belum ada favorit. Tekan tombol Favorit pada lagu di tab genre atau mood.")
        else:
            st.subheader(f"Favorit saya ({len(ss.favorit)})")
            for j in list(ss.favorit):
                baris(j, "fav")
            c1, c2 = st.columns([2, 1])
            c1.button("Rekomendasikan dari favorit saya", key="rek_fav", type="primary", width="stretch",
                      icon=":material/auto_awesome:", on_click=lambda: ss.update(fav_aktif=True, putar=None))
            c2.download_button("Unduh favorit (CSV)",
                               df.loc[ss.favorit, ["track_id", "title", "artist", "genre", "subgenre"]].to_csv(index=False),
                               "favorit.csv", "text/csv", width="stretch", icon=":material/download:")
            if ss.fav_aktif:
                st.subheader("Rekomendasi sesuai selera favoritmu")
                daftar(rec.rekomendasi(rec.vektor_lagu(ss.favorit), exclude=ss.favorit, **kw), "favrek")
        st.file_uploader("Punya file favorit sebelumnya? Unggah di sini (CSV)", type="csv", key="unggah",
                         on_change=impor_favorit, help="Favorit hilang saat halaman di-refresh; unduh dulu agar bisa dipulihkan.")
        if ss.get("pesan_impor"):
            getattr(st, "success" if ss.pesan_impor[0] == "ok" else "error")(ss.pesan_impor[1])

elif menu == "Dataset Big Data":
    hero("Dataset Big Data Musik", "Gambaran data lagu yang menjadi dasar sistem rekomendasi.", "Data")
    ringkas = ROOT / "data" / "ringkasan_pipeline.txt"
    tahun = df["year"].dropna()
    html('<div class="kartu">' + "".join(f"<div><span>{k}</span><b>{v}</b></div>" for k, v in (
        ("Jumlah lagu", f"{len(df):,}"), ("Artis unik", f"{df['artist'].nunique():,}"),
        ("Genre", df["genre"].nunique()), ("Subgenre", df["subgenre"].nunique()),
        ("Fitur audio", len(FITUR)), ("Rentang tahun", f"{int(tahun.min())}-{int(tahun.max())}"))) + "</div>")

    if ringkas.exists():
        st.subheader("Pembersihan data (pipeline)")
        st.caption("Dari data mentah menjadi data bersih yang siap dipakai. Selisihnya adalah data kosong dan lagu duplikat.")
        langkah = [l.rsplit("=", 1) for l in ringkas.read_text(encoding="utf-8").splitlines() if "=" in l]
        besar = max(int(v) for _, v in langkah)
        for nama, v in langkah:
            html(f'<div class="baris"><span class="lbl">{escape(nama)}</span>'
                 f'<div style="flex:1"><div class="bar"><i style="width:{int(v) / besar * 100:.0f}%"></i></div></div>'
                 f'<span class="nilai">{int(v):,}</span></div>')
    c1, c2 = st.columns(2)
    c1.subheader("Lagu per genre")
    c1.bar_chart(df["genre"].value_counts(), color="#1fc16b")
    c2.subheader("Lagu per tahun rilis (sejak 1990)")
    c2.bar_chart(tahun[tahun >= 1990].astype(int).value_counts().sort_index(), color="#1fc16b")

    st.subheader("Rata-rata karakter audio seluruh lagu")
    st.caption("Persen = skala 0-100% dari Spotify. Penjelasan tiap fitur ada di menu Panduan.")
    baris_tabel = []
    for f in FITUR:
        nama, sat, _ = FITUR_INFO[f]
        k = 100 if sat == "%" else 1
        baris_tabel.append({"Fitur": f"{nama} ({sat})", "Rata-rata": round(df[f].mean() * k, 1),
                            "Terendah": round(df[f].min() * k, 1), "Tertinggi": round(df[f].max() * k, 1)})
    st.dataframe(pd.DataFrame(baris_tabel), width="stretch", hide_index=True)

    st.subheader("Peta kemiripan lagu")
    st.caption("Setiap titik adalah satu lagu (3.000 sampel). Titik yang berdekatan berkarakter audio mirip; warna = genre.")
    idx = np.random.default_rng(0).choice(len(df), min(3000, len(df)), replace=False)
    zc = rec.Z[idx] - rec.Z[idx].mean(axis=0)
    _, _, vt = np.linalg.svd(zc, full_matrices=False)
    pc = zc @ vt[:2].T
    st.scatter_chart(pd.DataFrame({"PC1": pc[:, 0], "PC2": pc[:, 1], "genre": df["genre"].to_numpy()[idx]}),
                     x="PC1", y="PC2", color="genre")

elif menu == "Evaluasi":
    hero("Evaluasi Sistem", "Seberapa baik sistem dibanding menebak asal-asalan?", "Kualitas")
    st.markdown("Sistem diuji dengan memilih ribuan lagu acuan, lalu memeriksa apakah lagu yang direkomendasikan "
                "**bergenre sama**. Genre tidak dipakai saat menghitung kemiripan, jadi ini ujian yang adil.")
    nq = st.selectbox("Jumlah lagu acuan yang diuji", [500, 1000, 1500, 3000], index=2, key="nq",
                      help="Makin banyak makin akurat, tetapi lebih lama.")

    @st.cache_data(show_spinner="Menghitung...")
    def jalankan(nq):
        return evaluasi(rec, n_query=nq)

    if st.button("Jalankan evaluasi", key="eval_klik", type="primary", icon=":material/play_arrow:"):
        hasil = jalankan(nq)
        m = hasil[(hasil.metode == "Cosine (model)") & (hasil.k == 10)].iloc[0]
        a = hasil[(hasil.metode == "Baseline acak") & (hasil.k == 10)].iloc[0]
        html('<div class="kartu">' + "".join(f"<div><span>{k}</span><b>{v}</b></div>" for k, v in (
            ("Ketepatan genre (sistem)", f"{m['genre@k']*100:.0f}%"), ("Jika asal pilih", f"{a['genre@k']*100:.0f}%"),
            ("Ketepatan subgenre (sistem)", f"{m['subgenre@k']*100:.0f}%"),
            ("Jika asal pilih ", f"{a['subgenre@k']*100:.0f}%"))) + "</div>")
        st.success(f"Dari 10 lagu rekomendasi, rata-rata sekitar {m['genre@k']*10:.0f} lagu bergenre sama "
                   f"({m['genre@k']/a['genre@k']:.1f}x lebih baik daripada asal pilih) dan subgenre sama "
                   f"{m['subgenre@k']/a['subgenre@k']:.1f}x lebih baik.")
        tabel = hasil.rename(columns={"metode": "Metode", "k": "Jumlah lagu (k)", "genre@k": "Ketepatan genre (%)",
                                      "subgenre@k": "Ketepatan subgenre (%)", "keragaman_artis": "Keragaman artis (%)",
                                      "cakupan_katalog": "Cakupan katalog (%)",
                                      "popularitas_rata2": "Popularitas rata-rata (0-100)"})
        for c in ("Ketepatan genre (%)", "Ketepatan subgenre (%)", "Keragaman artis (%)", "Cakupan katalog (%)"):
            tabel[c] = (tabel[c] * 100).round(1)
        tabel["Popularitas rata-rata (0-100)"] = tabel["Popularitas rata-rata (0-100)"].round(1)
        st.subheader("Tabel lengkap")
        st.dataframe(tabel, width="stretch", hide_index=True)
        with st.expander("Cara membaca tabel"):
            st.markdown("- **Ketepatan genre/subgenre**: persen rekomendasi yang genre/subgenrenya sama dengan lagu acuan.\n"
                        "- **Keragaman artis**: 100% berarti semua lagu dalam satu daftar berasal dari artis berbeda.\n"
                        "- **Cakupan katalog**: persen lagu katalog yang pernah muncul sebagai rekomendasi.\n"
                        "- **Baseline acak/terpopuler**: pembanding sederhana. Sistem yang baik harus jauh di atasnya.")
        st.caption("Angka mutlak wajar sedang: lagu dari genre berbeda bisa berkarakter audio mirip, "
                   "dan ada 24 subgenre yang sulit dibedakan hanya dari audio.")

else:
    hero("Panduan", "Cara kerja sistem dalam bahasa sederhana.", "Bantuan")
    st.subheader("Bagaimana sistem ini bekerja?")
    st.markdown("1. **Data**: setiap lagu punya 9 angka karakter audio dari Spotify (energi, tempo, dan seterusnya).\n"
                "2. **Menyamakan skala**: angka-angka itu disetarakan agar tempo (puluhan-ratusan) tidak mengalahkan energi (0-1).\n"
                "3. **Mengukur kemiripan**: dua lagu dibandingkan dengan *cosine similarity*; makin searah karakter audionya, makin mirip.\n"
                "4. **Merekomendasikan**: lagu dengan kemiripan tertinggi terhadap pilihanmu (genre, mood, atau favorit) ditampilkan, "
                "dengan batas jumlah lagu per artis agar bervariasi.")
    st.subheader("Apa arti \"Kecocokan 95%\"?")
    st.markdown("Itu tingkat kemiripan karakter audio lagu dengan profil yang dicari. **100% = identik**, "
                "makin kecil makin berbeda. Profil bisa berupa ciri khas sebuah genre, suasana yang kamu atur, "
                "atau rata-rata dari lagu-lagu favoritmu.")
    st.subheader("Kamus fitur audio")
    st.dataframe(pd.DataFrame([{"Fitur": f"{n} ({s})", "Artinya": d} for n, s, d in FITUR_INFO.values()]),
                 width="stretch", hide_index=True)
    st.subheader("Pertanyaan umum")
    st.markdown("- **Kenapa lagu Indonesia sedikit?** Hanya 719 lagu (sekitar 3% katalog); genre Indonesia bisa dipilih di tab genre.\n"
                "- **Kenapa favorit hilang saat refresh?** Favorit disimpan di sesi browser. Unduh CSV-nya dan unggah lagi untuk memulihkan.\n"
                "- **Kenapa pemutar kadang kosong?** Pemutar memakai Spotify; butuh internet dan sebagian lagu mungkin tidak tersedia di wilayahmu.\n"
                "- **Apakah sistem tahu seleraku?** Hanya dari lagu yang kamu favoritkan; tidak ada data pengguna lain.")
