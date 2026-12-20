import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from recommender import MusicRecommender  # noqa: E402
from evaluation import evaluasi  # noqa: E402


@pytest.fixture(scope="module")
def rec():
    return MusicRecommender(pd.read_csv(ROOT / "data" / "musik.csv"))


def test_tidak_merekomendasikan_lagu_sendiri(rec):
    hasil = rec.rekomendasi(rec.vektor_lagu([0]), 10, exclude=[0])
    assert 0 not in hasil.index and len(hasil) == 10


def test_filter_genre(rec):
    hasil = rec.rekomendasi(rec.vektor_lagu([0]), 10, genre=["rock"])
    assert set(hasil["genre"]) == {"rock"}


def test_batas_per_artis(rec):
    hasil = rec.rekomendasi(rec.vektor_lagu([0]), 20, max_per_artis=1)
    assert hasil["artist"].is_unique


def test_mood_energi_tinggi_lebih_energik_dari_rendah(rec):
    tinggi = rec.rekomendasi(rec.vektor_mood({"energy": 0.95}), 20)
    rendah = rec.rekomendasi(rec.vektor_mood({"energy": 0.1}), 20)
    e = rec.df.set_index(rec.df.index)["energy"]
    assert e[tinggi.index].mean() > e[rendah.index].mean() + 0.3


def test_pencarian_karakter_khusus_tidak_error(rec):
    assert len(rec.cari("(")) >= 0


def test_model_lebih_baik_dari_acak(rec):
    e = evaluasi(rec, ks=(10,), n_query=300)
    g = e[e.k == 10].set_index("metode")["genre@k"]
    assert g["Cosine (model)"] > 1.5 * g["Baseline acak"]


def test_vektor_genre_dan_acak(rec):
    v = rec.vektor_genre("rock")
    a = rec.rekomendasi(v, 10, genre=["rock"], acak=1)
    b = rec.rekomendasi(v, 10, genre=["rock"], acak=2)
    assert set(a["genre"]) == {"rock"} and set(a.index) != set(b.index)
    sub = rec.rekomendasi(rec.vektor_genre("edm", "big room"), 10, genre=["edm"], subgenre="big room")
    assert set(sub["subgenre"]) == {"big room"}


def test_tahun_kosong_tetap_tampil_dan_kecocokan_persen(rec):
    hasil = rec.rekomendasi(rec.vektor_genre("indonesia"), 20, genre=["indonesia"], tahun=(2000, 2023),
                            max_per_artis=0)
    assert len(hasil) == 20                                    # lagu Indonesia tanpa tahun tidak ikut tersaring
    assert hasil["kecocokan"].between(0, 100).all() and hasil["kecocokan"].dtype.kind == "i"


def test_urutan_menurun_menurut_kecocokan(rec):
    h = rec.rekomendasi(rec.vektor_genre("pop"), 20, genre=["pop"], bobot_pop=0.4, max_per_artis=2)
    assert h["kecocokan"].is_monotonic_decreasing


def test_impor_favorit_dari_track_id(rec):
    ids = rec.df["track_id"].iloc[[3, 7]].tolist() + ["tidak-ada"]
    assert rec.indeks_dari_ids(ids) == [3, 7]


def test_tampilan_tanpa_emoji():
    import re
    pola = re.compile("[\U0001F000-\U0001FAFF\u2190-\u21FF\u23E9-\u23FF\u25A0-\u25FF\u2600-\u27BF\u2B00-\u2BFF\uFE0F]")
    kode = (ROOT / "app.py").read_text(encoding="utf-8")
    assert not pola.findall(kode), pola.findall(kode)


def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()


def _tombol(at, awalan):
    return [b for b in at.button if b.key and b.key.startswith(awalan)]


def test_klik_genre_langsung_tampil_lagu_dengan_tombol_putar_dan_favorit():
    at = _app()
    assert not at.exception
    at.button(key="g_edm").click().run()
    assert not at.exception
    assert len(_tombol(at, "p_genre_")) == 10 and len(_tombol(at, "f_genre_")) == 10
    at.button(key="acak").click().run()
    assert not at.exception and len(_tombol(at, "p_genre_")) == 10
    at.selectbox(key="sub").set_value("big room").run()          # pilih subgenre
    assert not at.exception and len(_tombol(at, "p_genre_")) == 10
    at.button(key="g_indonesia").click().run()                    # ganti genre -> subgenre kembali "Semua"
    assert not at.exception and at.selectbox(key="sub").value == "Semua"


def test_putar_dan_favorit_tidak_menghilangkan_hasil():
    at = _app()
    at.button(key="g_pop").click().run()
    _tombol(at, "p_genre_")[0].click().run()
    assert not at.exception and at.session_state["putar"].startswith("genre:")
    assert len(_tombol(at, "p_genre_")) == 10                      # daftar tidak hilang setelah klik
    _tombol(at, "f_genre_")[0].click().run()
    _tombol(at, "f_genre_")[1].click().run()
    assert len(at.session_state["favorit"]) == 2
    assert "None" not in [m.value.strip() for m in at.markdown]   # tidak ada teks 'None' nyasar
    assert len(_tombol(at, "f_fav_")) == 2                        # muncul di tab favorit
    at.button(key="rek_fav").click().run()
    assert not at.exception and len(_tombol(at, "p_favrek_")) == 10
    _tombol(at, "f_fav_")[0].click().run()                         # hapus dari favorit
    assert len(at.session_state["favorit"]) == 1


def test_angka_ditampilkan_sebagai_persen():
    at = _app()
    at.button(key="g_pop").click().run()
    md = " ".join(m.value for m in at.markdown)
    assert "kecocokan</span>" in md and "%</b>" in md
    import re
    assert not re.search(r'class="nilai">0\.\d', md)            # tidak ada skor gaya 0,xx


def test_preset_mood_langsung_menampilkan_hasil():
    at = _app()
    at.button(key="preset_1").click().run()                      # Semangat
    assert not at.exception and len(_tombol(at, "p_mood_")) == 10
    assert at.session_state["m_energy"] == 90 and at.session_state["m_tempo"] == 140


def test_mood_butuh_tombol():
    at = _app()
    assert len(_tombol(at, "p_mood_")) == 0
    at.button(key="mood_klik").click().run()
    assert not at.exception and len(_tombol(at, "p_mood_")) == 10


def test_cari_judul_dan_menu_lain():
    at = _app()
    at.text_input(key="cari").set_value("Dance Monkey").run()
    assert not at.exception and len(_tombol(at, "f_cari_")) >= 1
    for menu in ("Dataset Big Data", "Panduan", "Evaluasi"):
        at.sidebar.radio[0].set_value(menu).run()
        assert not at.exception
    at.button(key="eval_klik").click().run()
    assert not at.exception
