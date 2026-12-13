import ast
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

FITUR = ["acousticness", "danceability", "energy", "instrumentalness",
         "liveness", "speechiness", "valence", "loudness", "tempo"]
# Fitur yang ditampilkan ke pengguna: (nama mudah dipahami, kata sifat untuk ringkasan)
FITUR_UTAMA = {"energy": ("Energi", "bertenaga"), "valence": ("Keceriaan", "ceria"),
               "danceability": ("Enak untuk joget", "enak untuk joget"), "acousticness": ("Akustik", "akustik")}
ALGORITMA = ["Cosine Similarity", "KNN (Euclidean)"]
PENJELASAN = {ALGORITMA[0]: "membandingkan pola karakter lagu",
              ALGORITMA[1]: "membandingkan jarak antar lagu"}
ROOT = Path(__file__).parent
DATA = ROOT / "data" / "lagu_indo.csv"

st.set_page_config(page_title="Rekomendasi Musik Indonesia", page_icon="🎵", layout="wide")


def baca_genre(teks):
    try:
        return set(ast.literal_eval(teks))
    except (ValueError, SyntaxError, TypeError):
        return set()


@st.cache_data
def muat(path):
    df = pd.read_csv(path).dropna(subset=FITUR + ["artists"])
    df = df.drop_duplicates("artists").drop_duplicates("track_id").reset_index(drop=True)
    df["set_genre"] = df["genres"].apply(baca_genre)
    x = df[FITUR].to_numpy(float)
    std = x.std(axis=0)
    z = (x - x.mean(axis=0)) / np.where(std == 0, 1, std)
    return df, z


def rekomendasi(z, i, n, algoritma, kandidat, q=None):
    q = z[i] if q is None else q
    if algoritma == ALGORITMA[0]:
        norma = np.linalg.norm(z, axis=1) * np.linalg.norm(q)
        skor = z @ q / np.where(norma == 0, 1, norma)
    else:
        skor = 1 / (1 + np.linalg.norm(z - q, axis=1))
    idx = kandidat if i is None else kandidat[kandidat != i]
    idx = idx[np.argsort(-skor[idx], kind="stable")][:n]
    return idx, skor[idx]


def cocok_genre(df, i, idx):
    """Persentase rekomendasi yang punya minimal 1 genre sama."""
    asal = df.at[i, "set_genre"] - {"indonesian"}
    if not asal or len(idx) == 0:
        return np.nan
    return 100 * np.mean([bool(asal & df.at[j, "set_genre"]) for j in idx])


st.markdown("""<style>
.stApp{background:#121212}
[data-testid="stSidebar"]{background:#000}
.block-container{padding-top:3.5rem;max-width:1300px}
.kartu{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:12px 0 20px}
.kartu div{background:#1e1e1e;border-radius:12px;padding:16px}
.kartu span,.sub{color:#b3b3b3;font-size:13px}
.kartu b{display:block;font-size:28px;color:#fff}
.baris{display:flex;align-items:center;gap:12px;background:#1e1e1e;border-radius:8px;padding:10px 14px;margin-bottom:6px}
.nama{flex:1;min-width:0;color:#fff}
.bar{width:28%;height:6px;background:#333;border-radius:3px;overflow:hidden}
.bar i{display:block;height:100%;background:#1DB954}
.bar i.abu{background:#777}
.nilai{width:52px;text-align:right;color:#1DB954;font-weight:700}
.label{width:130px;color:#ddd;font-size:14px}
.unggul{background:linear-gradient(135deg,#1b3a28,#1e1e1e);border:1px solid #1DB954;border-radius:14px;padding:18px 20px;margin:4px 0 14px}
.unggul small{color:#1DB954;font-weight:700;letter-spacing:.5px}
.unggul .judul{font-size:22px;font-weight:700;color:#fff;margin:4px 0}
.ringkas{background:#1e1e1e;border-left:4px solid #1DB954;border-radius:8px;padding:12px 16px;margin:10px 0;color:#ddd}
.langkah{color:#b3b3b3;font-size:14px;margin-bottom:6px}
.langkah b{color:#1DB954}
[data-testid="stSidebar"] [role="radiogroup"] label{width:100%;padding:9px 12px;border-radius:8px}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#282828}
[data-testid="stSidebar"] [role="radiogroup"] label>div:first-child{display:none}
</style>""", unsafe_allow_html=True)


def html(isi):
    st.markdown(isi, unsafe_allow_html=True)


def bar(persen, kelas=""):
    persen = max(0, min(100, persen))
    return f'<div class="bar" style="flex:1"><i class="{kelas}" style="width:{persen:.0f}%"></i></div>'


if not DATA.exists():
    st.error(f"File {DATA} tidak ditemukan.")
    st.stop()
df, z = muat(str(DATA))
semua = np.arange(len(df))
genre_semua = df["set_genre"].explode().dropna()
genre_semua = genre_semua[genre_semua != "indonesian"]
daftar_genre = sorted(genre_semua.unique())


def _lagu_bergenre():
    return df.index[df["set_genre"].apply(lambda s: bool(s - {"indonesian"}))].to_numpy()


@st.cache_data
def evaluasi(n, alg):
    """Rata-rata % rekomendasi yang segenre, diuji pada SEMUA lagu bergenre spesifik."""
    punya = _lagu_bergenre()
    return float(np.nanmean([cocok_genre(df, a, rekomendasi(z, a, n, alg, semua)[0]) for a in punya]))


@st.cache_data
def tebak_acak():
    """Pembanding: peluang sebuah lagu acak segenre dengan lagu asal (nilai harapan eksak)."""
    sets = df["set_genre"].tolist()
    hasil = []
    for a in _lagu_bergenre():
        asal = sets[a] - {"indonesian"}
        cocok = sum(bool(asal & sets[j]) for j in range(len(sets)) if j != a)
        hasil.append(100 * cocok / (len(sets) - 1))
    return float(np.mean(hasil))


CARA_KERJA = """
**Cara kerja sistem**
1. **Data**: tiap lagu punya 9 angka fitur audio Spotify (energi, keceriaan, akustik, tempo, dll).
2. **Penyamaan skala**: semua fitur distandarkan (z-score) agar tempo/loudness tidak mendominasi.
3. **Titik acuan**: lagu yang Anda pilih, atau rata-rata lagu di genre yang dipilih.
4. **Hitung kemiripan** ke semua lagu lain, urutkan, lalu tampilkan yang teratas.
   - *Cosine Similarity*: membandingkan **pola** karakter (arah profil).
   - *KNN (Euclidean)*: membandingkan **jarak** angka profil.
5. **Penilaian di halaman perbandingan**: untuk setiap lagu bergenre, dicek berapa persen
   rekomendasinya punya minimal satu genre yang sama. Hasilnya dibandingkan dengan **tebak acak**
   agar jelas seberapa jauh algoritma lebih baik dari menebak.

*Keterbatasan:* kecocokan genre hanya ukuran pendekatan. Dua lagu bisa terdengar mirip walau beda label genre.
"""


def url_spotify(j, embed=False):
    jalur = "embed/track" if embed else "track"
    return f"https://open.spotify.com/{jalur}/{df.at[j, 'track_id']}"


def pemutar(j):
    if hasattr(st, "iframe"):
        st.iframe(url_spotify(j, True), height=152)
    else:
        components.iframe(url_spotify(j, True), height=152)


def tingkat(s):
    return "Sangat mirip" if s >= 0.8 else "Mirip" if s >= 0.5 else "Cukup mirip"


def genre_teks(j, utama=None):
    """Genre yang sedang dipilih ditaruh paling depan agar filter terlihat bekerja."""
    g = sorted(df.at[j, "set_genre"] - {"indonesian"}, key=lambda x: (x != utama, x))
    return ", ".join(g[:3]) or "genre umum Indonesia"


def daftar_lagu(idx, skor, mulai=1, label=False, utama=None, kembar=frozenset()):
    for no, (j, s) in enumerate(zip(idx, skor), mulai):
        ket = f"{genre_teks(j, utama)} · {tingkat(s)}" if label else genre_teks(j, utama)
        if j in kembar:
            ket += " · \u2713 juga dipilih algoritma lain"
        html(f'<div class="baris"><span class="sub">{no}</span>'
             f'<div class="nama">{escape(str(df.at[j, "artists"]))}'
             f'<div class="sub">{escape(ket)}</div></div>'
             f'{bar(s * 100)}<span class="nilai">{s:.2f}</span>'
             f'<a href="{url_spotify(j)}" target="_blank" title="Buka di Spotify">\u25B6</a></div>')


CUKUP_GENRE = "Cukup genre saja"


def cari_form(kunci_form):
    """Pilih genre; daftar lagu hanya berisi lagu di genre itu + 1 pilihan 'Cukup genre saja'."""
    jumlah = genre_semua.value_counts()
    a, b, c = st.columns([2, 3, 1])
    genre = a.selectbox("1. Pilih genre", list(jumlah.index) + ["Semua genre"],
                        format_func=lambda g: f"{g} ({jumlah[g]} lagu)" if g in jumlah else g,
                        key=f"{kunci_form}_genre")
    kandidat = semua
    if genre != "Semua genre":
        kandidat = semua[df["set_genre"].map(lambda s: genre in s).to_numpy()]
    judul = sorted(df.loc[kandidat, "artists"].astype(str))
    lagu = b.selectbox(f"2. Pilih lagu acuan ({len(judul)} lagu di genre ini)", [CUKUP_GENRE] + judul,
                       key=f"{kunci_form}_lagu_{genre}")  # key per genre: pilihan lama tidak 'nyangkut'
    n = c.selectbox("Jumlah", [5, 10, 20], index=1, key=f"{kunci_form}_n")
    if lagu == CUKUP_GENRE:
        i, q = None, z[kandidat].mean(axis=0)
        acuan = "semua genre" if genre == "Semua genre" else f"genre {genre}"
    else:
        i = int(df.index[df["artists"].astype(str) == lagu][0])
        q, acuan = z[i], lagu
    return i, q, n, kandidat, acuan, genre


def profil_audio(i, kandidat):
    cols = list(FITUR_UTAMA)
    pilihan = df.loc[kandidat, cols].mean() if i is None else df.loc[i, cols]
    return pilihan, df[cols].mean()


def ciri_khas(pilihan, rata):
    """Kalimat ringkas: 2 sifat yang paling menonjol dibanding rata-rata."""
    urut = sorted(FITUR_UTAMA, key=lambda f: -abs(pilihan[f] - rata[f]))[:2]
    bagian = [("lebih " if pilihan[f] >= rata[f] else "kurang ") + FITUR_UTAMA[f][1] for f in urut]
    return "Dibanding rata-rata lagu Indonesia, pilihan ini " + " dan ".join(bagian) + "."


st.sidebar.markdown("## \U0001F3B5 Music Recommender")
menu = st.sidebar.radio("Menu", ["Rekomendasi Lagu", "Perbandingan Algoritma"],
                        label_visibility="collapsed")
st.sidebar.caption("Mencari lagu dengan karakter suara yang mirip (9 fitur audio Spotify). "
                   "Skor 1.00 = sangat mirip.")

if menu == "Rekomendasi Lagu":
    st.title("Temukan Lagu yang Mirip")
    html('<div class="langkah"><b>Cara pakai:</b> pilih genre \u2192 (opsional) pilih lagu favorit \u2192 lihat daftar rekomendasi.</div>')
    artis = df["artists"].str.rsplit(" - ", n=1).str[-1].nunique()
    html('<div class="kartu">' + "".join(
        f"<div><span>{k}</span><b>{v}</b></div>" for k, v in (
            ("Total lagu", len(df)), ("Artis", artis), ("Genre unik", len(daftar_genre)))) + "</div>")
    with st.expander("Bagaimana sistem ini bekerja?"):
        st.markdown(CARA_KERJA)
    i, q, n, kandidat, acuan, genre = cari_form("rek")
    idx, skor = rekomendasi(z, i, n, ALGORITMA[0], kandidat, q)
    pilihan, rata = profil_audio(i, kandidat)
    kiri, kanan = st.columns([1.5, 1])
    with kiri:
        st.subheader(f"Rekomendasi untuk {acuan}")
        if len(idx):
            j, s = idx[0], skor[0]
            html(f'<div class="unggul"><small>\u2B50 PALING MIRIP</small>'
                 f'<div class="judul">{escape(str(df.at[j, "artists"]))}</div>'
                 f'<div class="sub">{escape(genre_teks(j, genre))} · {tingkat(s)} (skor {s:.2f}) · '
                 f'<a href="{url_spotify(j)}" target="_blank">Buka di Spotify \u25B6</a></div></div>')
            daftar_lagu(idx[1:], skor[1:], mulai=2, label=True, utama=genre)
        else:
            st.info("Belum ada lagu yang bisa direkomendasikan untuk pilihan ini.")
    with kanan:
        st.subheader("Dengarkan")
        putar = st.selectbox("Pilih lagu", list(idx) if i is None else [i, *idx],
                             format_func=lambda j: df.at[j, "artists"], label_visibility="collapsed")
        if putar is not None:
            pemutar(putar)
        st.subheader("Kenapa lagu ini cocok?")
        html(f'<div class="ringkas">{escape(ciri_khas(pilihan, rata))}</div>')
        html('<div class="sub">\U0001F7E9 pilihan Anda \u00A0 \u2B1C rata-rata semua lagu</div><br>')
        for f, (nama_f, _) in FITUR_UTAMA.items():
            html(f'<div class="baris"><span class="label">{nama_f}</span>'
                 f'<div style="flex:1;display:grid;gap:4px">{bar(pilihan[f] * 100)}'
                 f'{bar(rata[f] * 100, "abu")}</div></div>')

else:
    st.title("Algoritma Mana yang Lebih Akurat?")
    html('<div class="langkah">Dua cara menghitung "mirip" akan diadu: <b>Cosine Similarity</b> ' + PENJELASAN[ALGORITMA[0]] +
         ' dan <b>KNN (Euclidean)</b> ' + PENJELASAN[ALGORITMA[1]] + '.</div>')
    st.subheader("1. Atur contoh")
    i, q, n, kandidat, acuan, genre = cari_form("banding")
    sig = (genre, acuan, n)  # bila pilihan berubah, hasil lama disembunyikan sampai tombol ditekan lagi
    st.subheader("2. Jalankan perbandingan")
    if st.button("\u2696\uFE0F Bandingkan sekarang", type="primary", key="banding_klik"):
        st.session_state["banding_sig"] = sig

    if st.session_state.get("banding_sig") != sig:
        st.info("Atur contoh di atas, lalu tekan **Bandingkan sekarang**. Sistem akan menguji kedua algoritma "
                "pada semua lagu bergenre dan menunjukkan mana yang lebih akurat.")
        with st.expander("Bagaimana sistem ini bekerja?"):
            st.markdown(CARA_KERJA)
    else:
        with st.spinner("Menguji kedua algoritma pada semua lagu bergenre..."):
            skor_eval = {alg: evaluasi(n, alg) for alg in ALGORITMA}
            acak = tebak_acak()
            hasil = [rekomendasi(z, i, n, alg, kandidat, q) for alg in ALGORITMA]
        menang = max(skor_eval, key=skor_eval.get)
        selisih = abs(skor_eval[ALGORITMA[0]] - skor_eval[ALGORITMA[1]])

        st.subheader("3. Hasil: mana yang lebih akurat?")
        kesimpulan = ("Kedua algoritma hasilnya hampir sama." if selisih < 1 else
                      f"<b>{menang}</b> lebih akurat ({selisih:.1f} poin di atas yang lain).")
        html(f'<div class="ringkas">\U0001F3C6 {kesimpulan} Hasil terbaik {skor_eval[menang] - acak:.0f} poin di atas tebak acak.</div>')
        for nama_bar, nilai, kelas in [(alg, skor_eval[alg], "") for alg in ALGORITMA] + [("Tebak acak", acak, "abu")]:
            tanda = " \U0001F3C6" if nama_bar == menang and selisih >= 1 else ""
            html(f'<div class="baris"><span class="label" style="width:170px">{nama_bar}{tanda}</span>'
                 f'{bar(nilai, kelas)}<span class="nilai" style="width:64px">{nilai:.1f}%</span></div>')
        st.caption(f"Cara menilai: {len(_lagu_bergenre())} lagu bergenre diuji, masing-masing dicari {n} lagu mirip. "
                   "Angka = % rekomendasi yang punya minimal 1 genre sama dengan lagu asal. "
                   "Ini ukuran pendekatan, bukan kepuasan pendengar.")

        kembar = set(hasil[0][0]) & set(hasil[1][0])
        st.subheader(f"Contoh hasil untuk {acuan}")
        st.markdown(f"**{len(kembar)} dari {n}** lagu dipilih oleh kedua algoritma (ditandai \u2713). "
                    "Makin banyak yang sama, makin kecil bedanya dalam praktik.")
        for kolom, alg, (idx, skor) in zip(st.columns(2), ALGORITMA, hasil):
            with kolom:
                st.markdown(f"**{alg}**" + (" \U0001F3C6" if alg == menang and selisih >= 1 else ""))
                daftar_lagu(idx, skor, utama=genre, kembar=kembar)
        st.caption("Skor kedua algoritma beda skala, jadi bandingkan urutannya saja, bukan angkanya.")
        with st.expander("Bagaimana sistem ini bekerja?"):
            st.markdown(CARA_KERJA)
