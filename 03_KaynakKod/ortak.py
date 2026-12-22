"""Ortak yardımcılar: klasör yolları, Türkçe büyük/küçük harf, normalleştirme, harf kısıtı."""
import re
import unicodedata
from pathlib import Path

KOK = Path(__file__).resolve().parent
VERI = KOK / "veri"
HAM = VERI / "ham"
ISLENMIS = VERI / "islenmis"
SONUC = KOK / "sonuclar"
GORSEL = KOK.parent / "04_Gorseller"

TOHUM = 42

# Veri kaynakları (sürümleri sabit)
TAC_REPO = "Kamyar-zeinalipour/TAC"
TAC_REVIZYON = "04d2a041d20753eebf3b9eb8c959d2fde679ac8d"
TAC_DOSYA = "data/train-00000-of-00001.parquet"
TAC_SHA256 = "10d69e4b9a861b9a4cdfd0cb361d64acf17b00f119b2d0563925650c9e913644"
VIKISOZLUK_URL = ("https://dumps.wikimedia.org/trwiktionary/20261201/"
                  "trwiktionary-20261201-pages-articles.xml.bz2")

TR_HARFLER = "ABCÇDEFGĞHIİJKLMNOÖPQRSŞTUÜVWXYZ"
_HARF_RE = re.compile(f"[{TR_HARFLER}]+")
_SAPKA = str.maketrans({"Â": "A", "Î": "İ", "Û": "U"})
_ASCII = str.maketrans({"Ç": "C", "Ğ": "G", "İ": "I", "Ö": "O", "Ş": "S", "Ü": "U"})


def tr_buyuk(s: str) -> str:
    """Türkçe kurallarla büyük harf: i→İ, ı→I."""
    return s.replace("i", "İ").replace("ı", "I").upper()


def tr_kucuk(s: str) -> str:
    """Türkçe kurallarla küçük harf: İ→i, I→ı."""
    return s.replace("İ", "i").replace("I", "ı").lower()


def cevap_normal(s: str) -> str:
    """Cevabı karşılaştırma biçimine getirir: Türkçe büyük harf, şapkasız, birleşik işaretler temiz."""
    s = unicodedata.normalize("NFC", str(s).strip())
    return tr_buyuk(s).translate(_SAPKA)


def gecerli_cevap(s: str) -> bool:
    """Yalnızca Türkçe alfabedeki harflerden (Q, W, X dahil) oluşuyor mu?"""
    return bool(_HARF_RE.fullmatch(s))


def ascii_katla(s: str) -> str:
    """Türkçe harfleri ASCII karşılığına indirir (Türkçe karakter hatası tespiti için)."""
    return s.translate(_ASCII)


def ipucu_normal(s: str) -> str:
    """İpucu eşleştirme anahtarı: küçük harf, noktalama yok, tek boşluk."""
    s = tr_kucuk(unicodedata.normalize("NFC", str(s)))
    s = s.translate(str.maketrans({"â": "a", "î": "i", "û": "u"}))
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def maske_uyar(cevap: str, maske: str) -> bool:
    """maske örn. 'V__G_L': '_' bilinmeyen harf. Uzunluk ve bilinen harfler tutmalı."""
    if len(cevap) != len(maske):
        return False
    return all(m == "_" or m == c for m, c in zip(maske, cevap))


# ---------------------------------------------------------------- aday havuzu ve değerlendirme
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TAHMIN = SONUC / "tahminler"
KOSULLAR = ("K1", "K2")  # K1: yalnız harf sayısı · K2: harf sayısı + bilinen harfler (maske)


class AdayHavuzu:
    """Aday cevaplar; uzunluğa göre gruplanmış harf matrisi ile hızlı kısıt filtresi."""

    def __init__(self, cevaplar):
        self.cevaplar = np.array(list(cevaplar), dtype=object)
        self.uzunluk = np.array([len(c) for c in self.cevaplar])
        self._grup = {}
        for n in np.unique(self.uzunluk):
            idx = np.where(self.uzunluk == n)[0]
            harf = np.array([list(c) for c in self.cevaplar[idx]], dtype="<U1")
            self._grup[int(n)] = (idx, harf)

    def uyan(self, uzunluk: int, maske: str | None = None) -> np.ndarray:
        """Kısıta uyan adayların indisleri (K1: maske=None)."""
        if uzunluk not in self._grup:
            return np.array([], dtype=int)
        idx, harf = self._grup[uzunluk]
        if maske is None:
            return idx
        tamam = np.ones(len(idx), dtype=bool)
        for i, m in enumerate(maske):
            if m != "_":
                tamam &= harf[:, i] == m
        return idx[tamam]


def kisit_maskesi(satir, kosul):
    return satir.maske if kosul == "K2" else None


def basari(df: pd.DataFrame, adaylar: dict, k=(1, 5)) -> dict:
    """adaylar: kimlik → sıralı aday listesi. İlk-k doğruluk (%)."""
    sonuc = {}
    for kk in k:
        sonuc[f"ilk{kk}"] = round(100 * float(np.mean(
            [c in adaylar.get(i, [])[:kk] for i, c in zip(df.kimlik, df.cevap)])), 2)
    return sonuc


def tahmin_kaydet(sistem: str, kume: str, kosul: str, adaylar: dict, ilk_n: int = 20):
    TAHMIN.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"kimlik": list(adaylar), "adaylar": [list(v[:ilk_n]) for v in adaylar.values()]}) \
        .to_parquet(TAHMIN / f"{sistem}__{kume}__{kosul}.parquet", index=False)


def kume_oku(kume: str) -> pd.DataFrame:
    return pd.read_parquet(ISLENMIS / f"{kume}.parquet")


def referans(kume: str) -> pd.DataFrame:
    """Bir kümeyi çözerken kullanılabilecek bilgi: doğrulama için eğitim, test için eğitim + doğrulama."""
    egitim = kume_oku("egitim")
    return egitim if kume == "dogrulama" else pd.concat([egitim, kume_oku("dogrulama")], ignore_index=True)
