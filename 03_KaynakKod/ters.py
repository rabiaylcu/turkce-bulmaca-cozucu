"""Ters çiftler ve ikinci aşama için ortak yardımcılar.

Ters çift: "Millet → ULUS" kaydından "Ulus → MİLLET", "talep: istek" sözlük tanımından "İstek → TALEP" ve benzeri.
İpucu ya da tanım virgülle ayrılmış parçalara bölünür; tek kelimelik ve aday havuzunda bulunan parçalar alınır.
"""
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from ortak import ISLENMIS, cevap_normal, gecerli_cevap, ipucu_normal, tr_kucuk

AYRAC = re.compile(r"[,;/]")
TEMEL = ["tfidf", "gomme", "sozluk", "log_siklik", "sozlukte", "yeni", "sozluk_x_yeni",
         "tfidf_fark", "gomme_fark", "sozluk_fark"]
TERS = ["ters_i", "ters_s", "tam_i", "tam_s", "ters_i_fark", "ters_s_fark"]
ASAMA1 = TEMEL + TERS                          # 16 özellik
ASAMA2 = ASAMA1 + ["p1", "ce", "ce_fark"]      # + ilk aşama puanı ve kontrol modeli puanı
ILK_ADAY = 30                                  # kontrol modelinin okuduğu aday sayısı


def yaz(kelime):
    return kelime[:1] + tr_kucuk(kelime[1:])


def parcalar(metin):
    for w in AYRAC.split(str(metin)):
        w = cevap_normal(w.strip(" .?!\"'()"))
        if 2 <= len(w) <= 15 and gecerli_cevap(w):
            yield w


def ters_ciftler(metinler, cevaplar, havuz):
    """(cevap: metindeki kelime, ipucu: eski cevap) çiftleri."""
    t = {(w, c) for m, c in zip(metinler, cevaplar) for w in parcalar(m) if w != c and w in havuz}
    return pd.DataFrame(sorted(t), columns=["cevap", "ipucu"])


def tanim_temiz(tanimlar):
    """Tanımın başındaki "(halk ağzı)" gibi etiketleri atar."""
    return [re.sub(r"^\s*(\([^)]*\)\s*)+", "", str(x)) for x in tanimlar]


def ozellik_ekle(A):
    A = A.copy()
    A["yeni"] = (A.log_siklik == 0).astype(np.float32)
    A["sozluk_x_yeni"] = A.sozluk * A.yeni
    for k in ["tfidf", "gomme", "sozluk", "ters_i", "ters_s"]:
        A[f"{k}_fark"] = A[k] - A.groupby("kimlik")[k].transform("max")
    return A


def siralayici(tohum=0):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=50, random_state=tohum)


class AdayMetni:
    """Kontrol modelinin okuduğu aday metni: kelime, en çok 2 sözlük tanımı, en çok 4 eski ipucu."""

    def __init__(self, ref):
        s = pd.read_parquet(ISLENMIS / "sozluk.parquet")
        self.tanim = dict(zip(s.cevap, s.tanimlar))
        self.ipucu = ref.groupby("cevap").ipucu.apply(lambda x: x.drop_duplicates().tolist()).to_dict()

    def __call__(self, c, haric=None, ipuclu=True):
        p = [yaz(c)]
        if c in self.tanim:
            p.append("Tanım: " + " / ".join(str(x)[:120] for x in list(self.tanim[c])[:2]))
        if ipuclu:
            i = [x for x in self.ipucu.get(c, []) if haric is None or ipucu_normal(x) != haric][:4]
            if i:
                p.append("İpuçları: " + " / ".join(x[:60] for x in i))
        return ". ".join(p)
