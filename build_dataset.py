"""Membangun dataset gabungan (pipeline data) -> data/musik.csv

Sumber:
  1. data/spotify_songs.csv : ~33 ribu baris lagu Spotify (diunduh otomatis jika belum ada)
  2. data/lagu_indo.csv     : lagu Indonesia hasil penyaringan sebelumnya (opsional)

Langkah: baca -> samakan skema -> buang data kosong/tidak valid -> gabung playlist
-> hapus duplikat (track_id, lalu judul+artis) -> simpan data/musik.csv

Jalankan: python build_dataset.py
"""
import ast
import urllib.request
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"
URL = ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/"
       "data/2020/2020-01-21/spotify_songs.csv")
FITUR = ["danceability", "energy", "loudness", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo"]
KOLOM = ["track_id", "title", "artist", "genre", "subgenre", "year", "popularity",
         *FITUR, "sumber", "playlists"]


def muat_spotify():
    path = DATA / "spotify_songs.csv"
    if not path.exists():
        print("Mengunduh dataset Spotify ...")
        DATA.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    d = pd.read_csv(path)
    out = pd.DataFrame({
        "track_id": d["track_id"], "title": d["track_name"], "artist": d["track_artist"],
        "genre": d["playlist_genre"], "subgenre": d["playlist_subgenre"],
        "year": pd.to_numeric(d["track_album_release_date"].astype(str).str[:4], errors="coerce"),
        "popularity": d["track_popularity"], "sumber": "spotify",
        "playlists": d["playlist_id"].astype(str),
    })
    for f in FITUR:
        out[f] = d[f]
    return out


def muat_indonesia():
    path = DATA / "lagu_indo.csv"
    if not path.exists():
        return pd.DataFrame(columns=KOLOM)
    d = pd.read_csv(path)
    judul_artis = d["artists"].astype(str).str.rsplit(" - ", n=1, expand=True)

    def subgenre(teks):
        try:
            g = [x for x in ast.literal_eval(teks) if x != "indonesian"]
        except (ValueError, SyntaxError):
            g = []
        return g[0] if g else "indonesian"

    out = pd.DataFrame({
        "track_id": d["track_id"], "title": judul_artis[0],
        "artist": judul_artis[1] if judul_artis.shape[1] > 1 else "",
        "genre": "indonesia", "subgenre": d["genres"].apply(subgenre),
        "year": d.get("year"), "popularity": d["popularity"], "sumber": "indonesia",
        "playlists": "",
    })
    for f in FITUR:
        out[f] = d[f]
    return out


def bangun():
    mentah = pd.concat([muat_spotify(), muat_indonesia()], ignore_index=True)
    n_mentah = len(mentah)
    df = mentah.dropna(subset=["track_id", "title", "artist", *FITUR]).copy()
    n_valid = len(df)
    df = df[(df["tempo"] > 0) & df["title"].astype(str).str.strip().ne("")]
    n_bersih = len(df)

    # gabungkan playlist untuk lagu yang sama sebelum duplikat dibuang
    pl = df.groupby("track_id")["playlists"].agg(lambda s: ";".join(sorted({x for x in s if x})))
    # genre mayoritas per lagu (lagu yang sama bisa muncul di playlist genre berbeda)
    mode = df.groupby("track_id")[["genre", "subgenre"]].agg(lambda s: s.mode().iat[0])
    df = df.sort_values("popularity", ascending=False).drop_duplicates("track_id")
    df[["genre", "subgenre"]] = mode.loc[df["track_id"]].values
    df["playlists"] = pl.loc[df["track_id"]].values
    n_id = len(df)

    df["_k"] = df["title"].str.lower().str.strip() + "|" + df["artist"].str.lower().str.strip()
    df = df.drop_duplicates("_k").drop(columns="_k")
    n_final = len(df)

    df = df[KOLOM].reset_index(drop=True)
    df.to_csv(DATA / "musik.csv", index=False)
    ringkas = (f"Data mentah (gabungan sumber)={n_mentah}\nSetelah buang data kosong={n_valid}\n"
               f"Setelah buang tempo tidak valid={n_bersih}\nSetelah hapus duplikat ID lagu={n_id}\n"
               f"Data akhir (hapus duplikat judul+artis)={n_final}\n")
    (DATA / "ringkasan_pipeline.txt").write_text(ringkas, encoding="utf-8")
    print(ringkas)
    return df


if __name__ == "__main__":
    bangun()
