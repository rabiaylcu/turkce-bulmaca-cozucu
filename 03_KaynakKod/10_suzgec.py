"""Adım 10: BDM cevaplarının kaydedilmesi, kısıt süzgeci ve birleştirme denemesi (300 ipucu, test_llm).

llm_<model>    : BDM'nin ham cevabı.
suzgec_<model> : BDM adaylarından kısıta uymayanlar atılır (K1: harf sayısı, K2: harf sayısı + bilinen harfler).
                 Sıra korunur, başka aday eklenmez.
Birleştirme denemesi: kısıta uyan BDM adayları ile kendi modelin ilk 20 adayı karşılıklı sıra füzyonuyla
                 (RRF, k=60; Cormack vd., 2009) birleştirilir. Eşitlikte kendi modelin sırası kullanılır. İlk
                 tahminde anlamlı kazanç vermediği için ana sonuçlara alınmadı; yalnız özeti kaydedilir.
İki kural da ilk test değerlendirmesinden önce sabitlenmiştir.

Girdi : veri/llm_cevaplari/ayristirilmis.csv, veri/islenmis/test_llm.csv,
        sonuclar/tahminler/cozucu_iki_asama__test__K{1,2}.parquet
Çıktı : sonuclar/tahminler/{llm,suzgec}_<model>__test_llm__K{1,2}.parquet,
        sonuclar/tahminler/cozucu_iki_asama__test_llm__K{1,2}.parquet, sonuclar/birlestirme_denemesi.csv
"""
import pandas as pd
from scipy.stats import binomtest

from ortak import ISLENMIS, SONUC, TAHMIN, VERI, maske_uyar, tahmin_kaydet

KENDI = "cozucu_iki_asama"
MODELLER = ["chatgpt", "gemini", "claude"]
RRF_K = 60


def kisita_uyar(aday: str, satir, kosul: str) -> bool:
    if kosul == "K2":
        return maske_uyar(aday, satir.maske)
    return len(aday) == satir.uzunluk


def rrf(listeler: list[list[str]], k: int = RRF_K) -> list[str]:
    """Karşılıklı sıra füzyonu. Eşit puanda son listenin (kendi model) sırası belirleyicidir."""
    puan, oncelik = {}, {}
    for liste in listeler:
        for r, a in enumerate(liste, 1):
            puan[a] = puan.get(a, 0.0) + 1.0 / (k + r)
    for r, a in enumerate(listeler[-1]):
        oncelik[a] = r
    return sorted(puan, key=lambda a: (-puan[a], oncelik.get(a, len(oncelik))))


def main():
    llm = pd.read_csv(ISLENMIS / "test_llm.csv")
    satirlar = {r.kimlik: r for r in llm.itertuples()}
    cevaplar = pd.read_csv(VERI / "llm_cevaplari" / "ayristirilmis.csv", keep_default_na=False)
    kayit = []
    for kosul in ("K1", "K2"):
        kendi_tum = pd.read_parquet(TAHMIN / f"{KENDI}__test__{kosul}.parquet")
        kendi = {i: list(a) for i, a in zip(kendi_tum.kimlik, kendi_tum.adaylar) if i in satirlar}
        assert len(kendi) == len(llm), "kendi model 300 ipucunun hepsini kapsamıyor"
        tahmin_kaydet(KENDI, "test_llm", kosul, kendi)
        for model in MODELLER:
            alt = cevaplar[(cevaplar.model == model) & (cevaplar.kosul == kosul)]
            ham = {i: [a for a in s.split("|") if a] for i, s in zip(alt.kimlik, alt.adaylar)}
            assert set(ham) == set(satirlar), f"{model} {kosul}: eksik ipucu"
            suzulmus = {i: [a for a in v if kisita_uyar(a, satirlar[i], kosul)] for i, v in ham.items()}
            tahmin_kaydet(f"llm_{model}", "test_llm", kosul, ham)
            tahmin_kaydet(f"suzgec_{model}", "test_llm", kosul, suzulmus)
            # Birleştirme denemesi: ilk tahmin kendi modelle karşılaştırılır (kesin McNemar, düzeltmesiz)
            fuzyon = {i: rrf([suzulmus[i], kendi[i]])[0] == satirlar[i].cevap for i in ham}
            tek = {i: kendi[i][0] == satirlar[i].cevap for i in ham}
            f, k = (sum(x[i] and not y[i] for i in ham) for x, y in ((fuzyon, tek), (tek, fuzyon)))
            kayit.append({"bdm": model, "kosul": kosul, "kendi_ilk1": round(100 * sum(tek.values()) / len(ham), 2),
                          "birlesik_ilk1": round(100 * sum(fuzyon.values()) / len(ham), 2),
                          "yalniz_birlesik_dogru": f, "yalniz_kendi_dogru": k,
                          "p_duzeltmesiz": round(binomtest(f, f + k, 0.5).pvalue, 4)})
    tablo = pd.DataFrame(kayit)
    tablo.to_csv(SONUC / "birlestirme_denemesi.csv", index=False)
    print(tablo.to_string(index=False))


if __name__ == "__main__":
    main()
