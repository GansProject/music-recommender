# 🎵 Sistem Rekomendasi Musik (Tugas Big Data)

Sistem rekomendasi lagu berbasis **content-based filtering** (cosine similarity pada fitur audio Spotify),
dengan dashboard Streamlit.

## Dataset
- **Spotify Songs** (~33 ribu baris, `rfordatascience/tidytuesday`, diunduh otomatis oleh `build_dataset.py`)
- **Lagu Indonesia** (719 lagu, `data/lagu_indo.csv`, hasil penyaringan dataset Spotify sebelumnya)
- Setelah pembersihan dan penghapusan duplikat: **26.874 lagu**, 7 genre, 9 fitur audio (lihat `data/ringkasan_pipeline.txt`).

## Alur (pipeline)
1. `build_dataset.py`: unduh, samakan skema, buang data kosong/tidak valid, gabung playlist, hapus duplikat -> `data/musik.csv`
2. `recommender.py`: transformasi log untuk fitur miring -> z-score -> bobot fitur -> normalisasi L2 -> cosine similarity
3. `evaluation.py`: evaluasi offline (genre/subgenre@k, keragaman artis, cakupan katalog) dengan baseline acak dan terpopuler
4. `app.py`: dashboard

## Fitur rekomendasi
- **Pilih genre**: tekan tombol genre (edm, rap, r&b, pop, latin, rock, indonesia), langsung muncul lagu paling khas dari genre itu. Bisa dipersempit per subgenre, dan tombol **Acak lagi** memberi daftar baru.
- **Pilih mood**: atur energi, keceriaan, danceability, akustik, tempo, lalu tekan Rekomendasikan.
- **Favorit saya**: tekan 🤍 pada lagu mana pun, lalu minta rekomendasi dari seluruh favorit sekaligus. Favorit bisa diunduh sebagai CSV lalu diunggah lagi untuk memulihkan setelah refresh, dan lagu juga bisa dicari lewat judul/artis.
- Semua angka ditampilkan sebagai persen (kecocokan 0-100%, slider mood, popularitas) dengan chip ringkas ⚡ energi, 😊 keceriaan, 💃 danceability, 🥁 tempo.
- Mood siap pakai: Santai, Semangat, Galau, Pesta. Menu **Panduan** menjelaskan cara kerja dan arti tiap fitur audio.
- Setiap lagu punya tombol **▶ Putar** (pemutar Spotify muncul tepat di bawah lagunya).
- Tampilan gelap bergaya premium tanpa emoji, dengan logo di sidebar dan ikon tab browser (folder `assets/`).
- Pengaturan di sidebar: jumlah, tahun rilis, condong ke populer, batas lagu per artis.

## Cara menjalankan
Windows: klik dua kali `jalankan.bat`. Manual:
```
pip install -r requirements.txt
python build_dataset.py     # hanya jika data/musik.csv belum ada
streamlit run app.py
python -m pytest tests      # opsional (pip install -r requirements-dev.txt)
```

## Data
- `data/musik.csv`: data gabungan hasil `build_dataset.py` (26.874 lagu).
- `data/lagu_indo.csv`: 719 lagu Indonesia hasil penyaringan dataset Kaggle (data mentahnya tidak disertakan karena berukuran besar).
- *Spotify Songs*: diunduh otomatis oleh `build_dataset.py` dari proyek TidyTuesday (`rfordatascience/tidytuesday`, 2020-01-21).

## Mereproduksi angka pada naskah
```
python build_dataset.py     # membangun data/musik.csv
python -m pytest tests      # 17 tes otomatis
python tuning_bobot.py      # pencarian bobot fitur (hasilnya = BOBOT pada recommender.py)
python hitung_naskah.py     # seluruh angka evaluasi -> angka_naskah.json (butuh beberapa menit)
python ukur_waktu.py        # waktu komputasi dan spesifikasi komputer
```

## Hasil evaluasi (1.500 lagu acuan, k=10)
| Metode | Genre@10 | Subgenre@10 | Keragaman artis |
|---|---|---|---|
| Cosine (model) | 36,1% | 13,6% | 97,1% |
| Baseline acak | 16,4% | 4,0% | 99,8% |
| Baseline terpopuler | 15,3% | 4,4% | 100% |

Model 2,2x lebih tepat dari acak pada genre dan 3,4x pada subgenre. Bobot fitur dituning pada 600 query
dan diuji pada 1.500 query lain (skor naik dari 0,253 ke 0,260).

## Keterbatasan
- Tidak ada data pengguna (rating/riwayat putar), jadi relevansi didekati dengan genre; ini bukan ukuran selera sesungguhnya.
- Fitur audio saja tidak cukup memisahkan genre (rap, r&b, pop saling tumpang tindih), sehingga angka mutlaknya moderat.
- Lagu Indonesia hanya 2,7% katalog; lagu bergenre `indonesian` saja tidak punya subgenre spesifik.
