"""Adım 5: Referans (taban) sistemler.

  siklik : kısıta uyan, eğitimde en sık geçen cevap (alt sınır; ipucuna hiç bakmaz)
  ezber  : normalleştirilmiş ipucu daha önce aynen sorulduysa oradaki cevap(lar), yoksa boş (ezberin tavanı)

Kullanım: python 05_tabanlar.py            → doğrulama kümesi
          python 05_tabanlar.py --test     → test kümesi (yalnızca en sonda)
"""
import argparse
from collections import Counter, defaultdict

import numpy as np

from ortak import KOSULLAR, AdayHavuzu, basari, kisit_maskesi, kume_oku, referans, tahmin_kaydet, maske_uyar


def siklik(df, ref, kosul, n=20):
    say = ref.cevap.value_counts()
    havuz = AdayHavuzu(say.index)  # sıklığa göre azalan sırada
    return {s.kimlik: list(havuz.cevaplar[havuz.uyan(s.uzunluk, kisit_maskesi(s, kosul))[:n]])
            for s in df.itertuples()}


def ezber(df, ref, kosul, n=20):
    sozluk = defaultdict(Counter)
    for i, c in zip(ref.ipucu_norm, ref.cevap):
        sozluk[i][c] += 1
    sonuc = {}
    for s in df.itertuples():
        m = kisit_maskesi(s, kosul)
        aday = [c for c, _ in sozluk.get(s.ipucu_norm, Counter()).most_common()
                if len(c) == s.uzunluk and (m is None or maske_uyar(c, m))]
        sonuc[s.kimlik] = aday[:n]
    return sonuc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    kume = "test" if ap.parse_args().test else "dogrulama"
    df, ref = kume_oku(kume), referans(kume)
    for ad, f in [("siklik", siklik), ("ezber", ezber)]:
        for kosul in KOSULLAR:
            adaylar = f(df, ref, kosul)
            tahmin_kaydet(ad, kume, kosul, adaylar)
            gor = {g: basari(df[df.gorulme == g], adaylar)["ilk1"] for g in ["ayni_ipucu", "cevap_goruldu", "gorulmemis"]}
            print(f"{kume:9s} {ad:7s} {kosul}  {basari(df, adaylar)}  ilk1 görülmeye göre: {gor}")


if __name__ == "__main__":
    np.random.seed(0)
    main()
