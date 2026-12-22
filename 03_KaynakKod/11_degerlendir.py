"""Adım 11: Bütün sistemlerin değerlendirmesi (ölçütler, güven aralıkları, McNemar, hata türleri, kırılımlar).

İki değerlendirme kümesi vardır:
  test      : bütün test kümesi (2.907 ipucu, ht 2021–2023). Kendi çözücülerimiz ve referans sistemler.
  test_llm  : LLM'lere sorulan 300 ipucu. LLM'ler (ham ve süzülmüş) ve aynı ipuçlarında kendi çözücülerimiz.

Girdi : sonuclar/tahminler/<sistem>__<kume>__<kosul>.parquet, veri/islenmis/test.parquet, test_llm.csv
Çıktı : sonuclar/ham_sonuclar.csv        madde düzeyinde: sistem, kume, kosul, kimlik, ilk tahmin, doğru mu, hata türü
        sonuclar/ozet_sonuclar.csv       sistem × küme × koşul: ilk-1/3/5, ilk-1 için %95 bootstrap GA
        sonuclar/tablo2_ana_sonuclar.md  T2 · tablo3_ipucu_turu.md T3 · tablo4_hata_turleri.md T4 · tablo5_mcnemar.md T5
        sonuclar/kirilimlar.csv          görülmüş/görülmemiş, ipucu türü ve uzunluk grubuna göre ilk-1

Hata türleri (ilk tahmin için, sırayla ilk uyan): dogru · bos (cevap yok) · uzunluk (harf sayısı tutmuyor) ·
maske (K2: bilinen harfle çelişiyor) · tr_karakter (Türkçe harfler ASCII'ye indirgenince doğru) ·
gecerli_alt (veri setindeki cevap değil ama ipucuna uyan geçerli bir cevap; yalnız test_llm, elle işaretli:
sonuclar/gecerli_alternatif.csv) · yanlis. "ilk1_genis" = doğru + geçerli alternatif.
"""
import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

from ortak import ISLENMIS, SONUC, TAHMIN, TOHUM, ascii_katla, maske_uyar

BOOTSTRAP = 10_000
KENDI = "cozucu_iki_asama"
TERS, ILK = "cozucu_ters_hgb", "cozucu_ince_tum_hgb"  # birinci aşama (ters çiftli); tek aşamalı sistem
LLM = ["chatgpt", "gemini", "claude"]
TUR_SIRA = ["tanim", "es_anlam", "kategori", "ozel_ad", "kisaltma_simge", "yabanci_dil", "eski_dil",
            "argo_halk", "bosluk"]


def kumeler():
    test = pd.read_parquet(ISLENMIS / "test.parquet")
    test["uz_grup"] = pd.cut(test.uzunluk, [0, 4, 6, 99], labels=["2-4", "5-6", "7+"]).astype(str)
    llm = pd.read_csv(ISLENMIS / "test_llm.csv")
    llm["tur"] = llm.tur_elle  # 300'lük kümede elle düzeltilmiş tür kullanılır
    llm = llm.merge(test[["kimlik", "ipucu_baska_cevapla"]], on="kimlik", how="left")
    ortak = ["kimlik", "cevap", "uzunluk", "maske", "tur", "gorulme", "uz_grup"]
    return {"test": test[ortak], "test_llm": llm[ortak]}


def tahminleri_oku(kume_adi, kume):
    """Kümenin bütün sistemlerini okur; test_llm'de test tahminlerinin 300'lük kesitini de ekler."""
    dosyalar = {}
    for yol in sorted(TAHMIN.glob("*.parquet")):
        sistem, k, kosul = yol.stem.split("__")
        if k == kume_adi:
            dosyalar[(sistem, kosul)] = yol
        elif kume_adi == "test_llm" and k == "test":
            dosyalar.setdefault((sistem, kosul), yol)
    kimlikler = set(kume.kimlik)
    for (sistem, kosul), yol in dosyalar.items():
        p = pd.read_parquet(yol)
        p = p[p.kimlik.isin(kimlikler)]
        yield sistem, kosul, {i: list(a) for i, a in zip(p.kimlik, p.adaylar)}


def gecerli_alternatifler():
    yol = SONUC / "gecerli_alternatif.csv"
    if not yol.exists():
        return set()
    g = pd.read_csv(yol, keep_default_na=False)
    return {(k, i, t) for k, i, t, v in zip(g.kosul, g.kimlik, g.tahmin, g.gecerli) if v}


def hata_turu(tahmin, satir, kosul, gecerli=frozenset()):
    if tahmin == satir.cevap:
        return "dogru"
    if not tahmin:
        return "bos"
    if len(tahmin) != satir.uzunluk:
        return "uzunluk"
    if kosul == "K2" and not maske_uyar(tahmin, satir.maske):
        return "maske"
    if ascii_katla(tahmin) == ascii_katla(satir.cevap):
        return "tr_karakter"
    if (kosul, satir.kimlik, tahmin) in gecerli:
        return "gecerli_alt"
    return "yanlis"


def bootstrap_ga(dogru: np.ndarray, idx: np.ndarray) -> tuple[float, float]:
    """idx: (BOOTSTRAP, n) yeniden örnekleme indeksleri; aynı kümedeki bütün sistemler aynı indeksleri kullanır
    (eşleştirilmiş bootstrap), böylece aynı doğru/yanlış vektörü her zaman aynı aralığı verir."""
    ort = dogru[idx].mean(axis=1)
    return tuple(np.round(100 * np.percentile(ort, [2.5, 97.5]), 2))


def madde_tablosu():
    satirlar, gecerli = [], gecerli_alternatifler()
    for kume_adi, kume in kumeler().items():
        kayit = {r.kimlik: r for r in kume.itertuples()}
        for sistem, kosul, adaylar in tahminleri_oku(kume_adi, kume):
            if len(adaylar) != len(kume):
                raise SystemExit(f"{sistem} {kume_adi} {kosul}: {len(adaylar)}/{len(kume)} ipucu")
            for i, liste in adaylar.items():
                r = kayit[i]
                ilk = liste[0] if liste else ""
                satirlar.append({
                    "sistem": sistem, "kume": kume_adi, "kosul": kosul, "kimlik": i, "tahmin": ilk,
                    "d1": ilk == r.cevap, "d3": r.cevap in liste[:3], "d5": r.cevap in liste[:5],
                    "hata": hata_turu(ilk, r, kosul, gecerli if kume_adi == "test_llm" else frozenset()), "tur": r.tur, "gorulme": r.gorulme, "uz_grup": r.uz_grup})
    return pd.DataFrame(satirlar)


def ozet(M):
    indeksler = {}
    kayit = []
    for (sistem, kume, kosul), g in M.groupby(["sistem", "kume", "kosul"], sort=False):
        g = g.sort_values("kimlik")
        if kume not in indeksler:
            indeksler[kume] = np.random.default_rng(TOHUM).integers(0, len(g), size=(BOOTSTRAP, len(g)))
        alt, ust = bootstrap_ga(g.d1.to_numpy(float), indeksler[kume])
        kayit.append({"sistem": sistem, "kume": kume, "kosul": kosul, "n": len(g),
                      "ilk1": round(100 * g.d1.mean(), 4), "ga_alt": alt, "ga_ust": ust,
                      "ilk3": round(100 * g.d3.mean(), 4), "ilk5": round(100 * g.d5.mean(), 4),
                      "ilk1_genis": round(100 * g.hata.isin(["dogru", "gecerli_alt"]).mean(), 4)})
    return pd.DataFrame(kayit)


def mcnemar_satir(M, kume, kosul, a, b):
    g = M[(M.kume == kume) & (M.kosul == kosul)]
    x = g[g.sistem == a].set_index("kimlik").d1
    y = g[g.sistem == b].set_index("kimlik").d1.reindex(x.index)
    n01, n10 = int((~x & y).sum()), int((x & ~y).sum())
    p = mcnemar([[0, n01], [n10, 0]], exact=True).pvalue
    return {"kume": kume, "kosul": kosul, "A": a, "B": b, "ilk1_A": round(100 * x.mean(), 2),
            "ilk1_B": round(100 * y.mean(), 2), "yalniz_A_dogru": n10, "yalniz_B_dogru": n01, "p": p}


def mcnemar_tablosu(M):
    ciftler = []
    for kosul in ("K1", "K2"):
        for m in LLM:
            ciftler.append(("test_llm", kosul, KENDI, f"llm_{m}"))
        ciftler += [("test_llm", kosul, "llm_chatgpt", "llm_gemini"),
                    ("test_llm", kosul, "llm_chatgpt", "llm_claude"),
                    ("test_llm", kosul, "llm_gemini", "llm_claude"),
                    ("test", kosul, KENDI, ILK),                          # iki eklentinin toplam etkisi
                    ("test", kosul, TERS, ILK),                           # ters çiftlerin etkisi
                    ("test", kosul, KENDI, TERS),                         # kontrol modelinin etkisi
                    ("test", kosul, ILK, "cozucu_hazir_tum_hgb"),         # ince ayarın etkisi
                    ("test", kosul, ILK, "cozucu_ince_tum"),              # HGB vs lojistik regresyon
                    ("test", kosul, "cozucu_ince_tum", "cozucu_ince_tum_temel"),  # yenilik özellikleri
                    ("test", kosul, KENDI, "cozucu_ince_tfidf"),
                    ("test", kosul, KENDI, "ezber")]
    T = pd.DataFrame([mcnemar_satir(M, *c) for c in ciftler])
    # Çoklu karşılaştırma: Holm düzeltmesi
    sira = T.p.sort_values().index
    m = len(T)
    holm = np.maximum.accumulate([(m - k) * T.p[i] for k, i in enumerate(sira)])
    T.loc[sira, "p_holm"] = np.minimum(holm, 1.0)
    return T


def kirilimlar(M):
    parcalar = []
    for alan in ("gorulme", "tur", "uz_grup"):
        g = M.groupby(["kume", "kosul", "sistem", alan]).agg(n=("d1", "size"), ilk1=("d1", "mean")).reset_index()
        g["ilk1"] = (100 * g.ilk1).round(2)
        parcalar.append(g.rename(columns={alan: "deger"}).assign(alan=alan))
    return pd.concat(parcalar, ignore_index=True)


def md(df, yol, baslik, not_=""):
    (SONUC / yol).write_text(f"# {baslik}\n\n{df.to_markdown(index=False)}\n\n{not_}\n", encoding="utf-8")


ANA_SISTEMLER = ["siklik", "ezber", "cozucu_ince_tfidf", "cozucu_ince_gomme", "cozucu_ince_sozluk",
                 "cozucu_hazir_tum_hgb", "cozucu_ince_tum", ILK, TERS, KENDI,
                 "llm_chatgpt", "llm_gemini", "llm_claude",
                 "suzgec_chatgpt", "suzgec_gemini", "suzgec_claude"]


def main():
    M = madde_tablosu()
    M.to_csv(SONUC / "ham_sonuclar.csv", index=False)
    O = ozet(M)
    O.to_csv(SONUC / "ozet_sonuclar.csv", index=False)

    # T2: ana sonuçlar (ilk-1 [%95 GA], ilk-3)
    T2 = O[O.sistem.isin(ANA_SISTEMLER)].copy()
    T2["ilk3"], T2["ilk5"] = T2.ilk3.round(2), T2.ilk5.round(2)
    T2["ilk1 [%95 GA]"] = T2.apply(lambda r: f"{r.ilk1:.1f} [{r.ga_alt:.1f}–{r.ga_ust:.1f}]", axis=1)
    T2 = T2.pivot_table(index="sistem", columns=["kume", "kosul"], values=["ilk1 [%95 GA]", "ilk3"],
                        aggfunc="first").reindex(ANA_SISTEMLER).dropna(how="all")
    T2.columns = [f"{k} {c} {v}" for v, k, c in T2.columns]
    T2 = T2[sorted(T2.columns, key=lambda c: (c.split()[0] != "test", c.split()[1], "ilk3" in c))]
    md(T2.reset_index(), "tablo2_ana_sonuclar.md", "Tablo 2: Ana sonuçlar (%)",
       "ilk-1 için %95 bootstrap güven aralığı (10.000 tekrar). test: 2.907 ipucu; test_llm: 300 ipucu.")

    # T3: ipucu türü (test_llm, ilk-1)
    K = kirilimlar(M)
    K.to_csv(SONUC / "kirilimlar.csv", index=False)
    t3 = K[(K.kume == "test_llm") & (K.alan == "tur") & K.sistem.isin([KENDI, "llm_chatgpt", "llm_gemini", "llm_claude"])]
    T3 = t3.pivot_table(index="deger", columns=["kosul", "sistem"], values="ilk1").reindex(TUR_SIRA).dropna(how="all")
    T3.columns = [f"{k} {s}" for k, s in T3.columns]
    T3.insert(0, "n", t3.groupby("deger").n.first().reindex(T3.index))
    md(T3.reset_index().rename(columns={"deger": "tür"}), "tablo3_ipucu_turu.md",
       "Tablo 3: İpucu türüne göre ilk-1 doğruluk (%), 300 ipucu")

    # T4: hata türleri (test_llm)
    h = M[(M.kume == "test_llm") & M.sistem.isin([KENDI, "llm_chatgpt", "llm_gemini", "llm_claude"])]
    T4 = pd.crosstab([h.kosul, h.sistem], h.hata).reindex(
        columns=["dogru", "gecerli_alt", "yanlis", "tr_karakter", "uzunluk", "maske", "bos"], fill_value=0)
    md(T4.reset_index(), "tablo4_hata_turleri.md", "Tablo 4: İlk tahminin hata türü (300 ipucu, adet)")

    # T5: McNemar
    T5 = mcnemar_tablosu(M)
    T5.to_csv(SONUC / "mcnemar.csv", index=False)
    T5f = T5.assign(p=T5.p.map(lambda v: f"{v:.2g}"), p_holm=T5.p_holm.map(lambda v: f"{v:.2g}"))
    md(T5f, "tablo5_mcnemar.md", "Tablo 5: Sistem çiftleri için kesin McNemar testi (ilk-1)",
       "yalniz_A_dogru / yalniz_B_dogru: yalnız bir sistemin doğru bildiği ipucu sayısı. p_holm: Holm düzeltmeli.")

    print(T2.to_string())
    print(T4.to_string())
    print(T5f[["kume", "kosul", "A", "B", "ilk1_A", "ilk1_B", "yalniz_A_dogru", "yalniz_B_dogru", "p_holm"]].to_string())


if __name__ == "__main__":
    main()
