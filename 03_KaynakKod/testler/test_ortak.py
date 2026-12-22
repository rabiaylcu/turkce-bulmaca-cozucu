import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ortak import (ascii_katla, cevap_normal, gecerli_cevap, ipucu_normal,  # noqa: E402
                   maske_uyar, tr_buyuk, tr_kucuk)

temizle = importlib.import_module("02_temizle")


def test_turkce_buyuk_kucuk():
    assert tr_buyuk("işaret") == "İŞARET"
    assert tr_buyuk("ılık") == "ILIK"
    assert tr_kucuk("IŞIK İZİ") == "ışık izi"


def test_cevap_normal_sapka_ve_bosluk():
    assert cevap_normal(" âmâ ") == "AMA"
    assert cevap_normal("Îmân") == "İMAN"
    assert cevap_normal("karış") == "KARIŞ"


def test_gecerli_cevap():
    assert gecerli_cevap("KARAMSAR")
    assert gecerli_cevap("WATT")
    assert not gecerli_cevap("PUHU KUŞU")
    assert not gecerli_cevap("ST.JOHNS")
    assert not gecerli_cevap("")


def test_ascii_katla():
    assert ascii_katla("KARIŞ") == "KARIS"
    assert ascii_katla("İASOS") == "IASOS"


def test_maske():
    assert maske_uyar("VARGEL", "V__G_L")
    assert not maske_uyar("PİSTON", "V__G_L")
    assert not maske_uyar("VARGELL", "V__G_L")


def test_ipucu_normal():
    assert ipucu_normal("Bedbin,  Kötümser!") == "bedbin kötümser"
    assert ipucu_normal("İSTANBUL'un semti") == ipucu_normal("istanbul un semti")


def test_ipucu_temizle():
    assert temizle.ipucu_temizle("Bıçak bilemek Nedir?") == "Bıçak bilemek"
    assert temizle.ipucu_temizle("Erdemli, Üstün, Parlak Nedir?") == "Erdemli, üstün, parlak"
    assert temizle.ipucu_temizle("Küçük tutamlar halinde boyanmış saç.") == "Küçük tutamlar halinde boyanmış saç"


def test_tanim_temizle():
    assert temizle.tanim_temizle("{{t|dil=tr|felsefe|psikoloji}} [[bedbin]]") == "(felsefe, psikoloji) bedbin"
    assert temizle.tanim_temizle("{{tr-ünlü-çekimi}}</text>") is None
    assert temizle.tanim_temizle("''[[getirtmek]]'' [[fiil]]inin [[bildirme kipi]] olumsuz çekimi") is None
    assert temizle.tanim_temizle("[[kaş]]larını [[çatmak|çatıp]] somurtmak") == "kaşlarını çatıp somurtmak"


tur = importlib.import_module("04_ipucu_turu")


def test_ipucu_turu():
    assert tur.ipucu_turu("Stronsiyumun simgesi") == "kisaltma_simge"
    assert tur.ipucu_turu("Eski dilde damar") == "eski_dil"
    assert tur.ipucu_turu("Argoda para") == "argo_halk"
    assert tur.ipucu_turu("Senegalin başkenti") == "ozel_ad"
    assert tur.ipucu_turu("Bir ilimiz") == "ozel_ad"
    assert tur.ipucu_turu("Bir tür kömür") == "kategori"
    assert tur.ipucu_turu("Talih, baht, şans") == "es_anlam"
    assert tur.ipucu_turu("Namlı, ünlü") == "es_anlam"
    assert tur.ipucu_turu("Mermi izi inceleme") == "tanim"


def test_maske_sabit_ve_oran():
    m = tur.maske_olustur("KARAMSAR", 123)
    assert m == tur.maske_olustur("KARAMSAR", 123)
    assert len(m) == 8 and m.count("_") == 5
    assert tur.maske_olustur("SR", 1).count("_") == 1
