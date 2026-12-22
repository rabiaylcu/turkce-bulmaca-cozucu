"""Adım 3: Tarihsel bölme ve ezber etiketleri.

Gerçek yayın tarihi yalnızca Habertürk (ht) satırlarında var, bu yüzden:
  eğitim     = bs + bc (tarihsiz) + ht 2018–2019
  doğrulama  = ht 2020
  test       = ht 2021–2023
Doğrulama/test'ten çıkarılanlar: görsele dayalı ipuçları, cevabı ipucunda geçenler, 2 harften kısa cevaplar,
küme içi tekrarlar (ilk yayın tutulur).

Ezber etiketi (`gorulme`): doğrulama için eğitime, test için eğitim+doğrulamaya göre
  ayni_ipucu    : aynı (normalleştirilmiş ipucu, cevap) çifti daha önce var
  cevap_goruldu : cevap var ama başka ipuçlarıyla
  gorulmemis    : cevap hiç görülmemiş

Çıktılar: veri/islenmis/{egitim,dogrulama,test}.parquet, sonuclar/tablo_bolme.md, sonuclar/bolme_ozeti.json
"""
import json

import pandas as pd

from ortak import ISLENMIS, SONUC

EGITIM_SON_YIL, DOGRULAMA_YILI = 2019, 2020


def kume_ata(df):
    yil = df.yil.fillna(0)
    return pd.Series(
        ["egitim" if (k != "ht" or y <= EGITIM_SON_YIL) else "dogrulama" if y == DOGRULAMA_YILI else "test"
         for k, y in zip(df.kaynak, yil)], index=df.index)


def degerlendirme_suz(g, oz, ad):
    once = len(g)
    g = g[~g.resimli & ~g.cevap_ipucunda & (g.uzunluk >= 2)]
    oz[f"{ad}_cikarilan_resim_cevap_kisa"] = once - len(g)
    once = len(g)
    g = g.sort_values(["tarih", "kimlik"]).drop_duplicates(["ipucu_norm", "cevap"])
    oz[f"{ad}_cikarilan_kume_ici_tekrar"] = once - len(g)
    return g.copy()


def etiketle(g, referans):
    ciftler = set(zip(referans.ipucu_norm, referans.cevap))
    cevaplar = set(referans.cevap)
    ht_ciftler = set(zip(referans[referans.kaynak == "ht"].ipucu_norm, referans[referans.kaynak == "ht"].cevap))
    ipucu_cevap = referans.groupby("ipucu_norm").cevap.agg(set).to_dict()
    etiket, kaynak, baska = [], [], []
    for i, c in zip(g.ipucu_norm, g.cevap):
        if (i, c) in ciftler:
            etiket.append("ayni_ipucu")
            kaynak.append("ht_onceki" if (i, c) in ht_ciftler else "bs_bc")
        else:
            etiket.append("cevap_goruldu" if c in cevaplar else "gorulmemis")
            kaynak.append("")
        baska.append(bool(ipucu_cevap.get(i, set()) - {c}))
    g["gorulme"] = etiket
    g["goruldugu_kaynak"] = kaynak
    g["ipucu_baska_cevapla"] = baska  # aynı ipucu önceden farklı bir cevapla da sorulmuş
    return g


def main():
    df = pd.read_parquet(ISLENMIS / "tac_temiz.parquet")
    df["kume"] = kume_ata(df)
    oz = {}
    egitim = df[df.kume == "egitim"].copy()
    dog = etiketle(degerlendirme_suz(df[df.kume == "dogrulama"], oz, "dogrulama"), egitim)
    test = etiketle(degerlendirme_suz(df[df.kume == "test"], oz, "test"), pd.concat([egitim, dog]))

    for ad, g in [("egitim", egitim), ("dogrulama", dog), ("test", test)]:
        g.to_parquet(ISLENMIS / f"{ad}.parquet", index=False)
        oz[f"{ad}_satir"] = len(g)

    satirlar = []
    for ad, g in [("Eğitim", egitim), ("Doğrulama", dog), ("Test", test)]:
        s = {"Küme": ad, "İpucu–cevap": len(g), "Benzersiz cevap": g.cevap.nunique(),
             "Dönem": ("bs+bc (tarihsiz), ht 2018–2019" if ad == "Eğitim" else
                       f"ht {g.tarih.min():%Y-%m}–{g.tarih.max():%Y-%m}")}
        if "gorulme" in g:
            for e in ["ayni_ipucu", "cevap_goruldu", "gorulmemis"]:
                s[e] = f"%{100 * (g.gorulme == e).mean():.1f}"
        satirlar.append(s)
    t = pd.DataFrame(satirlar).fillna("")
    (SONUC / "tablo_bolme.md").write_text(t.to_markdown(index=False) + "\n", encoding="utf-8")
    for ad, g in [("dogrulama", dog), ("test", test)]:
        oz[f"{ad}_gorulme"] = g.gorulme.value_counts().to_dict()
        oz[f"{ad}_ayni_ipucu_kaynagi"] = g[g.gorulme == "ayni_ipucu"].goruldugu_kaynak.value_counts().to_dict()
        oz[f"{ad}_ipucu_baska_cevapla"] = int(g.ipucu_baska_cevapla.sum())
    (SONUC / "bolme_ozeti.json").write_text(json.dumps(oz, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(oz, ensure_ascii=False, indent=2))
    print(t.to_markdown(index=False))


if __name__ == "__main__":
    main()
