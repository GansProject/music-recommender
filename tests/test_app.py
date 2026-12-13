import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import backend_api as b

client = TestClient(b.app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_search_regex_chars_do_not_crash():
    assert client.get("/api/songs", params={"q": "("}).status_code == 200


def test_recommend_excludes_self_and_validates():
    r = client.get("/api/recommend/0", params={"n": 5}).json()["recommendations"]
    assert len(r) == 5 and b.loader.df.at[0, "title"] not in [x["title"] for x in r]
    assert client.get("/api/recommend/999999").status_code == 404
    assert client.get("/api/recommend/0", params={"n": 0}).status_code == 422


def test_mining_rejects_single_class():
    assert client.get("/api/mining/compare").status_code == 400


def test_dashboard_runs_both_menus():
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "dashboard_simple.py"), default_timeout=120).run()
    assert not at.exception and not at.error
    at.sidebar.radio[0].set_value("Perbandingan Algoritma").run()
    assert not at.exception and not at.error


def test_comparison_runs_only_after_button():
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "dashboard_simple.py"), default_timeout=120).run()
    at.sidebar.radio[0].set_value("Perbandingan Algoritma").run()
    md = " ".join(m.value for m in at.markdown)
    assert "\U0001F3C6" not in md and 'class="nilai"' not in md          # belum ada angka sebelum tombol ditekan
    at.button(key="banding_klik").click().run()
    md = " ".join(m.value for m in at.markdown)
    assert not at.exception and "Tebak acak" in md and "\U0001F3C6" in md  # setelah ditekan: hasil + pembanding
    at.selectbox(key="banding_n").set_value(5).run()                       # ganti pilihan -> hasil lama disembunyikan
    assert 'class="nilai"' not in " ".join(m.value for m in at.markdown)


def test_song_dropdown_lists_only_selected_genre():
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "dashboard_simple.py"), default_timeout=120).run()
    at.selectbox(key="rek_genre").set_value("ska").run()
    opsi = at.selectbox(key="rek_lagu_ska").options
    assert opsi[0] == "Cukup genre saja" and len(opsi) == 1 + 66   # 66 lagu ska + 1 pilihan kosong
    assert not at.exception
    at.selectbox(key="rek_lagu_ska").set_value(opsi[1]).run()
    assert not at.exception
    assert "ska" in " ".join(m.value for m in at.markdown)         # genre terpilih terlihat di hasil
