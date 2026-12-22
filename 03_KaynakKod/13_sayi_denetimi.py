"""Adım 13: Bildirideki sayıların sonuç dosyalarından yeniden hesaplanıp denetlenmesi.

Her iddia, ham veya sonuç dosyalarından yeniden hesaplanır, bildiri biçimine (TR: 1.234 / 12,3 · EN: 1,234 / 12.3)
çevrilir ve iki bildirinin (01_Bildiri/*.docx) metninde aranır. Bulunamayan her iddia "YOK" olarak yazılır.
Sonda bildiride geçen ama hiçbir iddiayla eşleşmeyen sayılar elle bakılmak üzere listelenir.

Girdi : veri/islenmis/*, sonuclar/*, 01_Bildiri/*.docx
Çıktı : ekrana rapor; sonuclar/sayi_denetimi.txt. Bütün iddialar bulunursa çıkış kodu 0.
Kullanım: python 13_sayi_denetimi.py
"""
import importlib.util
import json
import random
import re
import sys
import zipfile

import numpy as np
import pandas as pd

from ortak import ISLENMIS, KOK, SONUC, TOHUM, referans
from ters import ASAMA1, ASAMA2, tanim_temiz, ters_ciftler

BILDIRI = KOK.parent / "01_Bildiri"
DOSYALAR = {"tr": BILDIRI / "Bildiri_Turkce_Bulmaca_Cozucu.docx", "en": BILDIRI / "Paper_English_Crossword_Solver.docx"}
KENDI, LLM = "cozucu_iki_asama", ["chatgpt", "gemini", "claude"]
TERS, ILK = "cozucu_ters_hgb", "cozucu_ince_tum_hgb"  # ters çiftli birinci aşama; tek aşamalı sistem


# ---------------------------------------------------------------- metin ve biçim

def docx_metni(yol):
    xml = zipfile.ZipFile(yol).read("word/document.xml").decode("utf-8")
    xml = re.sub(r"</w:p>", "\n", xml)
    metin = re.sub(r"<[^>]+>", "", xml)
    for a, b in [("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"), ("&quot;", '"'), ("&apos;", "'"), ("⁠", "")]:
        metin = metin.replace(a, b)
    return metin


def bicim(x, dil, ondalik=1):
    """Sayıyı bildiri biçimine çevirir."""
    if isinstance(x, (int, np.integer)) or ondalik == 0:
        s = f"{int(round(x)):,}"
        return s.replace(",", ".") if dil == "tr" else s
    s = f"{x:.{ondalik}f}"
    return s.replace(".", ",") if dil == "tr" else s


def var_mi(metin, s):
    return re.search(r"(?<![\d.,])" + re.escape(s) + r"(?![\d]|[.,]\d)", metin) is not None


# ---------------------------------------------------------------- iddialar

def iddialar():
    """(bölüm, açıklama, değer, ondalık) listesi. Değerler yalnız dosyalardan hesaplanır."""
    I = []

    def ekle(bolum, ad, deger, ondalik=1):
        I.append((bolum, ad, deger, ondalik))

    # Veri
    tem = json.loads((SONUC / "temizlik_ozeti.json").read_text())
    tac = pd.read_parquet(ISLENMIS / "tac_temiz.parquet")
    sozluk = pd.read_parquet(ISLENMIS / "sozluk.parquet")
    ht = tac[tac.kaynak == "ht"]
    ekle("veri", "TAC ham satır", tem["ham_satir"])
    ekle("veri", "harf dışı cevap", tem["cikarilan_harf_disi_cevap"])
    ekle("veri", "birleştirilen tekrar", tem["birlestirilen_tekrar"])
    ekle("veri", "temiz çift", len(tac))
    ekle("veri", "farklı cevap", tac.cevap.nunique())
    ekle("veri", "Habertürk çift", len(ht))
    ekle("veri", "sözlük madde başı", len(sozluk))
    ekle("veri", "sözlük tanım", int(sozluk.tanimlar.map(len).sum()))
    ekle("veri", "Habertürk cevaplarının sözlükte olma oranı (%)", 100 * ht.cevap.isin(set(sozluk.cevap)).mean())

    kumeler = {k: pd.read_parquet(ISLENMIS / f"{k}.parquet") for k in ("egitim", "dogrulama", "test")}
    llm = pd.read_csv(ISLENMIS / "test_llm.csv")
    for k, g in kumeler.items():
        ekle("veri", f"{k} satır", len(g))
    for ad, g in [("doğrulama", kumeler["dogrulama"]), ("test", kumeler["test"]), ("BDM alt kümesi", llm)]:
        for e in ("ayni_ipucu", "cevap_goruldu", "gorulmemis"):
            ekle("veri", f"{ad} {e} (%)", 100 * (g.gorulme == e).mean())
    ekle("veri", "BDM alt kümesi", len(llm))
    bol = json.loads((SONUC / "bolme_ozeti.json").read_text())
    ekle("veri", "bölmeden sonra çıkarılan ipucu", sum(v for k, v in bol.items() if k.endswith(("_resim_cevap_kisa", "_kume_ici_tekrar"))))
    ekle("veri", "kümelerin toplamı", sum(len(g) for g in kumeler.values()))
    tur = pd.read_csv(SONUC / "elle_denetim_ipucu_turu.csv")
    ekle("veri", "tür kuralı doğruluğu (%)", 100 * (1 - tur.degisti.mean()))
    ekle("veri", "türü düzeltilen ipucu", int(tur.degisti.sum()))
    for t, n in llm.tur_elle.value_counts().items():
        ekle("veri", f"tür sayısı {t}", int(n))

    # İnce ayar çiftleri
    spec = importlib.util.spec_from_file_location("egit", KOK / "06_egit.py")
    egit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(egit)
    c = egit.ciftler(150_000, random.Random(TOHUM))
    ii = sum(x[2].startswith("query") for x in c)
    ekle("yöntem", "tek aşamalı sistem ince ayar çifti", len(c))
    egit2 = importlib.import_module("06b_egit_ters")
    c2, say = egit2.ciftler(random.Random(TOHUM))
    ekle("yöntem", "ince ayar çifti", len(c2))
    for ad, n in say.items():
        ekle("yöntem", f"{ad} çifti", n)
    ref = referans("test")
    soz = sozluk.explode("tanimlar")
    havuz = set(ref.cevap) | set(sozluk.cevap)
    ekle("yöntem", "ters ipucu çifti (test)", len(ters_ciftler(ref.ipucu, ref.cevap, havuz)))
    ekle("yöntem", "ters sözlük çifti (test)", len(ters_ciftler(tanim_temiz(soz.tanimlar), soz.cevap, havuz)))
    ekle("yöntem", "özellik sayısı 1", len(ASAMA1))
    ekle("yöntem", "özellik sayısı 2", len(ASAMA2))
    ekle("yöntem", "kontrol modeli soru sayısı", importlib.import_module("06c_egit_kontrol").SORU)
    for ad, bayt in (("ters_42", 2), ("kontrol", 2)):  # float16 ağırlıklar
        boyut = (KOK / "modeller" / ad / "model.safetensors").stat().st_size
        ekle("6", f"{ad} parametre (milyon)", boyut / bayt / 1e6, 0)

    # Elle denetim (geçerli alternatif)
    a = pd.read_csv(SONUC / "elle_denetim_alternatif.csv", keep_default_na=False)
    d = a[a.rabia.isin(["E", "H"])]
    p0 = (d.claude == d.rabia).mean()
    pe = (d.claude == "E").mean() * (d.rabia == "E").mean() + (d.claude == "H").mean() * (d.rabia == "H").mean()
    ekle("yöntem", "kör örneklem", len(a))
    ekle("yöntem", "kararsız madde", len(a) - len(d))
    ekle("yöntem", "değerlendirilen n", len(d))
    ekle("yöntem", "ham uyum (%)", 100 * p0)
    ekle("yöntem", "Cohen kappa", (p0 - pe) / (1 - pe), 2)
    ga = pd.read_csv(SONUC / "gecerli_alternatif.csv", keep_default_na=False)
    ham = pd.read_csv(SONUC / "ham_sonuclar.csv", keep_default_na=False)
    ham = ham[(ham.kume == "test_llm") & (ham.sistem == KENDI) & ham.hata.isin(["gecerli_alt", "yanlis"])]
    yeni = ga[ga.id > 541].merge(ham, on=["kosul", "kimlik", "tahmin"])  # etiketi kullanılan, sonradan eklenenler
    ekle("yöntem", "sonradan etiketlenen kendi tahmin", len(yeni))

    # Tablo 2 ve çözücü bileşenleri
    O = pd.read_csv(SONUC / "ozet_sonuclar.csv")
    K = pd.read_csv(SONUC / "kirilimlar.csv")
    H = pd.read_csv(SONUC / "ham_sonuclar.csv", keep_default_na=False)
    H["d1"] = H.d1.astype(str).eq("True")

    def oz(s, kume, kosul, alan="ilk1"):
        return float(O[(O.sistem == s) & (O.kume == kume) & (O.kosul == kosul)][alan].iloc[0])

    # Kırılımlar ham sonuçlardan tam kesirle hesaplanır: kirilimlar.csv 2 ondalığa yuvarlı olduğundan
    # (ör. 9/44 = 20,4545 → 20,45) ikinci yuvarlama yanlış sonuç verebilir (20,4; doğrusu 20,5).
    def kir(s, kume, kosul, deger, alan="ilk1"):
        satir = K[(K.sistem == s) & (K.kume == kume) & (K.kosul == kosul) & (K.deger == deger)].iloc[0]
        g = H[(H.sistem == s) & (H.kume == kume) & (H.kosul == kosul) & (H[satir.alan] == deger)]
        return len(g) if alan == "n" else 100 * g.d1.mean()

    T2 = ["siklik", "ezber", "cozucu_ince_tfidf", "cozucu_ince_gomme", "cozucu_ince_sozluk", "cozucu_ince_gomme+sozluk",
          "cozucu_ince_tum_temel", "cozucu_ince_tum", "cozucu_hazir_tum_hgb", ILK, TERS, KENDI]
    for s in T2:
        for k in ("K1", "K2"):
            ekle("Tablo 2", f"{s} {k}", oz(s, "test", k))
            ekle("Tablo 2", f"{s} {k} görülmemiş", kir(s, "test", k, "gorulmemis"))
    ekle("5.1", "HGB − LR (K1)", oz(ILK, "test", "K1") - oz("cozucu_ince_tum", "test", "K1"))
    ekle("5.1", "HGB − LR (K2)", oz(ILK, "test", "K2") - oz("cozucu_ince_tum", "test", "K2"))
    ekle("5.1", "ince ayar kazancı K1", oz(ILK, "test", "K1") - oz("cozucu_hazir_tum_hgb", "test", "K1"))
    ekle("5.1", "ince ayar kazancı K2", oz(ILK, "test", "K2") - oz("cozucu_hazir_tum_hgb", "test", "K2"))
    ekle("5.1", "kendi model K1 ilk-5", oz(KENDI, "test", "K1", "ilk5"))
    dog = pd.read_csv(SONUC / "cozucu_iki_asama_dogrulama.csv")
    ekle("5.1", "doğrulama K1", dog[(dog.sistem == KENDI) & (dog.kosul == "K1")].ilk1.iloc[0])

    # Tablo 3: doğrulamada üç tohum
    tk = pd.read_csv(SONUC / "tekrar_deneyleri_dogrulama.csv")
    ort = {}
    for grup in ("terssiz_", "ters_", "yalniz_kontrol", "iki_asama_"):
        for k in ("K1", "K2"):
            g = tk[tk.sistem.str.startswith(grup) & (tk.kosul == k)]
            assert len(g) == (1 if grup == "yalniz_kontrol" else 3)
            for alan in ("genel", "gorulmemis"):
                ort[grup, k, alan] = g[alan].mean()
                ekle("Tablo 3", f"{grup} {k} {alan} ort.", g[alan].mean())
                if len(g) == 3:
                    ekle("Tablo 3", f"{grup} {k} {alan} en düşük", g[alan].min())
                    ekle("Tablo 3", f"{grup} {k} {alan} en yüksek", g[alan].max())
    ekle("Tablo 3", "ters çift kazancı K1", ort["ters_", "K1", "genel"] - ort["terssiz_", "K1", "genel"])
    ekle("Tablo 3", "ters çift kazancı K1 görülmemiş", ort["ters_", "K1", "gorulmemis"] - ort["terssiz_", "K1", "gorulmemis"])
    a_, b_ = (tk[tk.sistem.str.startswith(g) & (tk.kosul == "K1")].genel for g in ("ters_", "terssiz_"))
    assert a_.min() > b_.max()
    dn = pd.read_csv(SONUC / "ise_yaramayan_denemeler.csv")
    dn = dn[dn.kosul == "K1"].reset_index(drop=True)
    ekle("5.1", "Vikipedi: önce", dn.onceki_ilk1[0])
    ekle("5.1", "Vikipedi: sonra", dn.yeni_ilk1[0])
    ekle("5.1", "gizleme: önce", dn.onceki_ilk1[1])
    ekle("5.1", "gizleme: sonra", dn.yeni_ilk1[1])
    ekle("5.1", "zincir p", float(dn.p[2]), 2)

    # Tablo 4
    T3 = [KENDI] + [f"llm_{m}" for m in LLM] + [f"suzgec_{m}" for m in LLM]
    for s in T3:
        for k in ("K1", "K2"):
            ekle("Tablo 4", f"{s} {k} ilk-1", oz(s, "test_llm", k))
            ekle("Tablo 4", f"{s} {k} GA alt", oz(s, "test_llm", k, "ga_alt"))
            ekle("Tablo 4", f"{s} {k} GA üst", oz(s, "test_llm", k, "ga_ust"))
            ekle("Tablo 4", f"{s} {k} geniş", oz(s, "test_llm", k, "ilk1_genis"))
        ekle("Tablo 4", f"{s} K1 ilk-3", oz(s, "test_llm", "K1", "ilk3"))

    Mc = pd.read_csv(SONUC / "mcnemar.csv")

    def mc(kume, kosul, A, B):
        return Mc[(Mc.kume == kume) & (Mc.kosul == kosul) & (Mc.A == A) & (Mc.B == B)].iloc[0]

    for k in ("K1", "K2"):
        r = mc("test_llm", k, KENDI, "llm_chatgpt")
        ekle("5.2", f"kendi − ChatGPT {k}", (r.yalniz_A_dogru - r.yalniz_B_dogru) / 3)
        assert r.p_holm < 0.001
        for ad, A, B in (("ters", TERS, ILK), ("kontrol", KENDI, TERS)):
            r = mc("test", k, A, B)
            ekle("5.1", f"{ad} kazancı {k}", 100 * (r.yalniz_A_dogru - r.yalniz_B_dogru) / 2907)
        assert mc("test", k, KENDI, ILK).p_holm < 0.001
    assert mc("test", "K1", TERS, ILK).p_holm < 0.001 and mc("test", "K1", KENDI, TERS).p_holm < 0.001
    ekle("5.1", "ters K2 p_holm", mc("test", "K2", TERS, ILK).p_holm, 2)
    ekle("5.1", "kontrol K2 p_holm", mc("test", "K2", KENDI, TERS).p_holm, 3)
    ekle("3", "görülmemiş test ipucu", int(kir(KENDI, "test", "K1", "gorulmemis", "n")))
    ekle("5.2", "kendi − Gemini/Claude en küçük fark (>24)",
         min(oz(KENDI, "test_llm", k) - oz(f"llm_{m}", "test_llm", k) for k in ("K1", "K2") for m in ("gemini", "claude")), 0)
    assert all(mc("test_llm", k, KENDI, f"llm_{m}").p_holm < 1e-10 for k in ("K1", "K2") for m in ("gemini", "claude"))
    assert mc("test_llm", "K1", "llm_gemini", "llm_claude").p_holm >= 0.05
    assert mc("test_llm", "K2", "llm_gemini", "llm_claude").p_holm < 0.05 and oz("llm_gemini", "test_llm", "K2") > oz("llm_claude", "test_llm", "K2")
    ekle("5.2", "ChatGPT K1 geniş artış", oz("llm_chatgpt", "test_llm", "K1", "ilk1_genis") - oz("llm_chatgpt", "test_llm", "K1"))
    ekle("5.2", "kendi K1 geniş artış", oz(KENDI, "test_llm", "K1", "ilk1_genis") - oz(KENDI, "test_llm", "K1"))
    sz = [oz(f"suzgec_{m}", "test_llm", "K1") - oz(f"llm_{m}", "test_llm", "K1") for m in LLM]
    ekle("5.2", "süzgeç K1 kazancı en düşük (yuvarlanmış)", min(sz), 0)
    ekle("5.2", "süzgeç K1 kazancı en yüksek (yuvarlanmış)", max(sz), 0)
    ekle("5.2", "kendi − süzgeçli ChatGPT K1", oz(KENDI, "test_llm", "K1") - oz("suzgec_chatgpt", "test_llm", "K1"))
    assert all(oz(f"suzgec_{m}", "test_llm", "K2") == oz(f"llm_{m}", "test_llm", "K2") for m in LLM)
    # Birleştirme denemesi: hiçbir durumda birleşik liste lehine anlamlı fark yok
    bd = pd.read_csv(SONUC / "birlestirme_denemesi.csv")
    assert not ((bd.p_duzeltmesiz < 0.05) & (bd.yalniz_birlesik_dogru > bd.yalniz_kendi_dogru)).any()

    # İpucu türleri (Şekil 3)
    def tur_(s, k, t):
        return kir(s, "test_llm", k, t)

    llm_s = [f"llm_{m}" for m in LLM]
    ekle("5.2 tür", "eski dil kendi K1", tur_(KENDI, "K1", "eski_dil"), 0)
    ekle("5.2 tür", "eski dil BDM en düşük", min(tur_(s, "K1", "eski_dil") for s in llm_s), 0)
    ekle("5.2 tür", "eski dil BDM en yüksek", max(tur_(s, "K1", "eski_dil") for s in llm_s), 0)
    ekle("5.2 tür", "argo kendi K1", tur_(KENDI, "K1", "argo_halk"), 0)
    ekle("5.2 tür", "argo BDM en düşük", min(tur_(s, "K1", "argo_halk") for s in llm_s), 0)
    ekle("5.2 tür", "argo BDM en yüksek", max(tur_(s, "K1", "argo_halk") for s in llm_s), 0)
    for t in ("kategori", "ozel_ad"):
        ekle("5.2 tür", f"{t} ChatGPT K1", tur_("llm_chatgpt", "K1", t), 0)
        ekle("5.2 tür", f"{t} kendi K1", tur_(KENDI, "K1", t), 0)
        ekle("5.2 tür", f"{t} kendi K2", tur_(KENDI, "K2", t), 0)
    kis = min(tur_(s, k, "kisaltma_simge") for s in [KENDI] + llm_s for k in ("K1", "K2"))
    ekle("5.2 tür", "kısaltma en düşük (bildiri: %87 ve üzeri)", kis, 0)

    # Tablo 5
    M = pd.read_csv(SONUC / "ham_sonuclar.csv", keep_default_na=False)
    h = M[(M.kume == "test_llm") & M.sistem.isin([KENDI] + llm_s)]
    T4 = pd.crosstab([h.kosul, h.sistem], h.hata)
    for (k, s), r in T4.iterrows():
        for alan in ("dogru", "gecerli_alt", "yanlis", "tr_karakter", "uzunluk") + (("maske",) if k == "K2" else ()):
            ekle("Tablo 5", f"{k} {s} {alan}", int(r.get(alan, 0)))
    ekle("5.3", "Claude K2 kısıt ihlali", int(T4.loc[("K2", "llm_claude")][["uzunluk", "maske"]].sum()))
    ekle("5.3", "ChatGPT K1 ihlal oranı (%)", 100 * T4.loc[("K1", "llm_chatgpt")].uzunluk / 300, 0)
    ekle("5.3", "Türkçe karakter en çok", int(T4.tr_karakter.max()))
    ekle("5.3", "Türkçe karakter en çok (%)", 100 * T4.tr_karakter.max() / 300, 0)
    for k in ("K1", "K2"):  # "Gemini ve Claude'un hatalarının yarısından fazlası kısıt ihlalidir"
        for m in ("llm_gemini", "llm_claude"):
            t = T4.loc[(k, m)]
            assert t.reindex(["uzunluk", "maske"]).fillna(0).sum() > (300 - t.dogru) / 2, (k, m)
    es = pd.read_csv(KOK / "veri" / "llm_mesajlari" / "eslesme.csv")
    ih = h[(h.kosul == "K1") & (h.sistem == "llm_chatgpt") & (h.hata == "uzunluk")].merge(es, on="kimlik")
    ekle("5.3", "ChatGPT K1 ihlal: en kalabalık paket", int(ih.paket.value_counts().max()))
    r = mc("test", "K2", ILK, "cozucu_ince_tum")
    ekle("5.1", "ağaç − LR K2 p_holm", r.p_holm, 2)
    from scipy.stats import binomtest
    for k, ond in (("K1", 2), ("K2", 2)):  # görülmemiş 44 ipucu: kendi model ↔ ChatGPT, kesin McNemar (düzeltmesiz)
        g = h[(h.kosul == k) & (h.gorulme == "gorulmemis")].pivot(index="kimlik", columns="sistem", values="d1")
        a_, b_ = int((g[KENDI] & ~g.llm_chatgpt).sum()), int((~g[KENDI] & g.llm_chatgpt).sum())
        ekle("5.4", f"görülmemiş kendi ↔ ChatGPT {k} p", binomtest(a_, a_ + b_, 0.5).pvalue, ond)

    # Ezber (Şekil 4)
    ekle("5.4", "kendi aynı ipucu K1", kir(KENDI, "test_llm", "K1", "ayni_ipucu"))
    ekle("5.4", "kendi aynı ipucu K2", kir(KENDI, "test_llm", "K2", "ayni_ipucu"))
    ekle("5.4", "kendi yalnız cevap K1", kir(KENDI, "test_llm", "K1", "cevap_goruldu"))
    ekle("5.4", "görülmemiş n", int(kir(KENDI, "test_llm", "K1", "gorulmemis", "n")))
    ekle("5.4", "kendi görülmemiş K1", kir(KENDI, "test_llm", "K1", "gorulmemis"))
    ekle("5.4", "ChatGPT görülmemiş K1", kir("llm_chatgpt", "test_llm", "K1", "gorulmemis"))
    ekle("5.4", "ChatGPT görülmemiş K2", kir("llm_chatgpt", "test_llm", "K2", "gorulmemis"))
    ekle("5.4", "kendi görülmemiş K2", kir(KENDI, "test_llm", "K2", "gorulmemis"))
    for k in ("K1", "K2"):
        ekle("5.4", f"tek aşamalı sistem görülmemiş {k}", kir(ILK, "test_llm", k, "gorulmemis"))
    cg = [kir("llm_chatgpt", "test_llm", "K1", g) for g in ("ayni_ipucu", "cevap_goruldu", "gorulmemis")]
    ekle("5.4", "ChatGPT K1 grup en düşük", min(cg))
    ekle("5.4", "ChatGPT K1 grup en yüksek", max(cg))
    ekle("6", "ChatGPT K1 geçerli alternatif", int(T4.loc[("K1", "llm_chatgpt")].gecerli_alt))
    ekle("8", "kendi − en iyi BDM K1 (yuvarlanmış)", oz(KENDI, "test_llm", "K1") - oz("llm_chatgpt", "test_llm", "K1"), 0)
    ekle("8", "kendi − en iyi BDM K2 (yuvarlanmış)", oz(KENDI, "test_llm", "K2") - oz("llm_chatgpt", "test_llm", "K2"), 0)
    return I, M


ORNEKLER = {  # Tablo 6: ipucu → (cevap, kendi, chatgpt, gemini, claude), K1 ilk tahmin
    "Eski dilde rüzgar, esinti": ("RİH", "RİH", "YEL", "SAB", "SEBA"),
    "Halk dilinde yumruk": ("SUMSUK", "SUMSUK", "YUMRUK", "YUMRUK", "YUDUMRUK"),
    "Argoda peşin para": ("TİKO", "TİKO", "AVANS", "PEŞİN", "KAŞE"),
    "Hukuk": ("TÜZE", "TÜZE", "HUKUK", "TÖRE", "HAKK"),
    "Kararından dönmeme": ("SEBAT", "SEBAT", "İNATÇI", "İNAT", "İNAT"),
    "Yönetici": ("MÜDÜR", "İDARE", "MÜDÜR", "MÜDÜR", "AMİR"),
    "Antlaşma": ("PAKT", "AHİT", "PAKT", "PAKT", "PAKT"),
    "Erzurum ilçesi": ("OLTU", "OLUR", "OLTU", "OLTU", "HINIS"),
}


def ornek_denetimi(M):
    llm = pd.read_csv(ISLENMIS / "test_llm.csv")
    hatalar = []
    for ipucu, beklenen in ORNEKLER.items():
        r = llm[llm.ipucu.str.replace(r"[\x80-\x9f]", "", regex=True).str.split().str.join(" ") == ipucu]  # veride "Argo\x92da" gibi bozuk karakterler var
        if len(r) != 1:
            hatalar.append(f"Tablo 6: '{ipucu}' 300'lük kümede tek değil ({len(r)})")
            continue
        r = r.iloc[0]
        g = M[(M.kume == "test_llm") & (M.kosul == "K1") & (M.kimlik == r.kimlik)].set_index("sistem").tahmin
        gercek = (r.cevap, g[KENDI]) + tuple(g[f"llm_{m}"] for m in LLM)
        if gercek != beklenen:
            hatalar.append(f"Tablo 6: '{ipucu}' beklenen {beklenen}, dosyada {gercek}")
    return hatalar


def main():
    if not all(y.exists() for y in DOSYALAR.values()):
        sys.exit(f"Bildiri dosyaları bulunamadı: {BILDIRI}")
    I, M = iddialar()
    metinler = {d: docx_metni(y) for d, y in DOSYALAR.items()}
    satirlar, eksik, kullanilan = [], 0, {d: set() for d in metinler}
    for bolum, ad, deger, ondalik in I:
        durum = []
        for d, metin in metinler.items():
            s = bicim(deger, d, ondalik)
            bulundu = var_mi(metin, s)
            if bulundu:
                kullanilan[d].add(s)
            durum.append(f"{d}:{'✓' if bulundu else 'YOK'}")
            eksik += not bulundu
        satirlar.append(f"{bolum:10s} {ad:55s} {bicim(deger, 'tr', ondalik):>10s}  {' '.join(durum)}")
    hatalar = ornek_denetimi(M)
    satirlar += ["", f"İddia sayısı: {len(I)} · bulunamayan (dil başına): {eksik}",
                 "Tablo 6 örnekleri: " + ("✓" if not hatalar else "; ".join(hatalar))]

    # Bildiride geçip hiçbir iddiayla eşleşmeyen sayılar (kaynakça, yıl, yöntem ayarları vb.: elle bakılır)
    for d, metin in metinler.items():
        govde = re.split(r"\n(?:KAYNAKÇA|REFERENCES)\s*\n", metin)[0]
        sayilar = set(re.findall(r"(?<![\w])\d[\d.,]*\d|(?<![\w.,])\d(?![\w])", govde))
        sayilar = {s.rstrip(".,") for s in sayilar}
        kalan = sorted(sayilar - kullanilan[d], key=lambda s: (len(s), s))
        satirlar.append(f"\n[{d}] iddiayla eşleşmeyen sayılar ({len(kalan)}): " + " ".join(kalan))

    rapor = "\n".join(satirlar)
    (SONUC / "sayi_denetimi.txt").write_text(rapor + "\n", encoding="utf-8")
    print(rapor)
    sys.exit(1 if eksik or hatalar else 0)


if __name__ == "__main__":
    main()
