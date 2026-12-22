"""Ters çiftler ve aday metni için birim testleri."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ters import ASAMA1, ASAMA2, AdayMetni, parcalar, tanim_temiz, ters_ciftler, yaz  # noqa: E402


def test_parcalar_yalniz_tek_kelime():
    assert list(parcalar("Millet, büyük topluluk; budun")) == ["MİLLET", "BUDUN"]


def test_ters_cift_havuzda_olmali():
    t = ters_ciftler(["Öğretmen", "Uzak yer", "Irak"], ["MUALLİM", "IRAK", "IRAK"], {"ÖĞRETMEN", "IRAK"})
    assert t.values.tolist() == [["ÖĞRETMEN", "MUALLİM"]]  # kendisiyle eşleşen ve çok kelimeli olanlar alınmaz


def test_yaz_turkce_kucuk_harf():
    assert yaz("IŞIK") == "Işık" and yaz("İSTEK") == "İstek"


def test_tanim_etiketi_atilir():
    assert tanim_temiz(["(halk ağzı) (eskimiş) istek"]) == ["istek"]


def test_sorulan_ipucu_aday_metninde_yok():
    m = AdayMetni(pd.DataFrame({"cevap": ["ZZZQ", "ZZZQ"], "ipucu": ["Deneme ipucu", "Başka ipucu"]}))
    assert "Deneme" in m("ZZZQ") and "Deneme" not in m("ZZZQ", haric="deneme ipucu")
    assert m("ZZZQ", ipuclu=False) == "Zzzq"


def test_ozellik_sayilari():
    assert (len(ASAMA1), len(ASAMA2)) == (16, 19)
