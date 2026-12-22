"""Adım 4: İpucu türü (kurallı), K2 harf maskeleri ve LLM'lere sorulacak 300'lük test alt kümesi.

Türler (öncelik sırasıyla ilk tutan atanır):
  kisaltma_simge   "YSK kısaltması", "Cıva simgesi", "Lesoto'nun plakası"
  yabanci_dil      "İngilizcede evet", "Fransızca su"
  eski_dil         "Eski dilde damar"
  argo_halk        "Argoda para", "Halk ağzında ..."
  bosluk           "Ahmet ... Dıranas"
  ozel_ad          coğrafya, kişi, eser, din/mitoloji: "Senegal'in başkenti", "Nuh'un oğlu"
  kategori         "Bir tür kömür", "Bir balık türü" (birden çok doğru cevap olabilir)
  es_anlam         tek kelimelik eş anlamlı(lar): "Girdap", "Talih, baht, şans"
  tanim            diğer açıklamalar: "Mermi izi inceleme"

Çıktılar: veri/islenmis/{dogrulama,test}.parquet (tur + maske sütunları eklenir),
          veri/islenmis/test_llm.csv, sonuclar/tablo_ipucu_turu.md
"""
import random
import re

import pandas as pd

from ortak import ISLENMIS, SONUC, TOHUM, VERI, ipucu_normal

KURALLAR = [
    ("kisaltma_simge", r"\b(kısaltma|kısaltması|kısaca|simge|simgesi|sembol|sembolü|plaka|plakası|plaka kodu|kodu)\b"),
    ("yabanci_dil", r"\b(ingilizce|fransızca|almanca|italyanca|ispanyolca|latince|arapça|farsça|rusça|japonca|yunanca|"
                    r"ingilizcede|fransızcada|almancada|italyancada|ispanyolcada|latincede|arapçada|farsçada|rusçada|"
                    r"japoncada|yunancada|yabancı dilde)\b"),
    ("eski_dil", r"\b(eski dilde|eski türkçede|eski türkçe|osmanlıcada|osmanlıca|eskiden|eskimiş)\b"),
    ("argo_halk", r"\b(argo|argoda|halk ağzında|halk ağzı|halk dilinde|yöresel|yörede|ağızda|kaba dilde|şivesi)\b"),
    ("bosluk", r"(\.\.\.|…)"),
    ("ozel_ad", r"\b(ilimiz|ilçemiz|kentimiz|başkent|başkenti|kent|şehir|kenti|kentte|şehri|ili|ilçesi|ülke|ülkesi|ırmak|"
                r"ırmağı|nehir|nehri|göl|gölü|dağları|adası|adaları|yarımada|limanı|bölgesi|para birimi|eski adı|"
                r"romanı|romanın|filmi|filmin|kralı|kraliçe|tanrısı|tanrıçası|peygamber|sure|suresi|mitoloji|"
                r"mitolojide|takımı|markası|gezegen|gezegeni|uydusu|şarkıcı|şarkıcısı|futbolcu|oyuncusu)\b"),
    ("kategori", r"((^|\s)bir (tür|çeşit|cins)\b|(^|\s)bir \w+( \w+)?$|\b(türü|çeşidi|cinsi)$)"),
]
_KURALLAR = [(ad, re.compile(desen)) for ad, desen in KURALLAR]
# Cümle içinde büyük harfle başlayan özel ad (ilk kelime hariç); sık geçen genel sözcükler dışarıda
_GENEL_ONEK = ("türk", "allah", "tanrı", "islam", "kuran", "hz", "hazret", "osmanlı")


def es_anlam_mi(ipucu: str) -> bool:
    """Tek kelime ya da virgülle ayrılmış tek kelimeler: "Girdap", "Talih, baht, şans"."""
    parcalar = [ipucu_normal(p) for p in re.split(r"[,;]", ipucu) if ipucu_normal(p)]
    return bool(parcalar) and all(len(p.split()) == 1 for p in parcalar)


def ipucu_turu(ipucu: str) -> str:
    n = ipucu_normal(ipucu)
    if es_anlam_mi(ipucu):
        return "es_anlam"
    for ad, desen in _KURALLAR[:6]:
        if desen.search(n):
            return ad
    kelimeler = re.findall(r"[^\W\d_]+", ipucu)
    if any(k[0].isupper() and not ipucu_normal(k).startswith(_GENEL_ONEK) for k in kelimeler[1:]):
        return "ozel_ad"
    if _KURALLAR[6][1].search(n):
        return "kategori"
    return "tanim"


def maske_olustur(cevap: str, kimlik: int, oran: float = 0.4) -> str:
    """Harflerin ~%40'ını açar (en az 1, en fazla n-1). Kimliğe bağlı tohum: her çalıştırmada aynı maske."""
    n = len(cevap)
    k = min(max(1, round(oran * n)), n - 1)
    acik = set(random.Random(TOHUM * 1_000_003 + int(kimlik)).sample(range(n), k))
    return "".join(c if i in acik else "_" for i, c in enumerate(cevap))


def uzunluk_grubu(n: int) -> str:
    return "2-4" if n <= 4 else "5-6" if n <= 6 else "7+"


def llm_alt_kumesi(test, n_toplam=300, kisaltma_ust=15, pilot_ipuclari=()):
    """Tür başına dengeli; tür içinde görülme × uzunluk grubuna orantılı (en büyük kalan yöntemi)."""
    havuz = test[~test.ipucu_norm.isin({ipucu_normal(p) for p in pilot_ipuclari})].copy()
    havuz["uz_grup"] = havuz.uzunluk.map(uzunluk_grubu)
    turler = havuz.tur.value_counts()
    # tür kotaları: eşit pay, küçük türlerin artanı diğerlerine dağıtılır
    kota, kalan, acik = {}, n_toplam, list(turler.index)
    while acik:
        pay = kalan // len(acik)
        sigan = [t for t in acik if min(turler[t], kisaltma_ust if t == "kisaltma_simge" else 10**9) <= pay]
        if not sigan:
            for i, t in enumerate(sorted(acik, key=lambda t: -turler[t])):
                kota[t] = pay + (1 if i < kalan - pay * len(acik) else 0)
            break
        for t in sigan:
            kota[t] = min(turler[t], kisaltma_ust if t == "kisaltma_simge" else 10**9)
            kalan -= kota[t]
            acik.remove(t)
    secilen = []
    for t, k in kota.items():
        g = havuz[havuz.tur == t]
        katman = g.groupby(["gorulme", "uz_grup"]).size()
        ideal = katman / katman.sum() * k
        adet = ideal.astype(int)
        for idx in (ideal - adet).sort_values(ascending=False).index[: k - adet.sum()]:
            adet[idx] += 1
        for (gor, uz), a in adet.items():
            if a:
                secilen.append(g[(g.gorulme == gor) & (g.uz_grup == uz)].sample(a, random_state=TOHUM))
    return pd.concat(secilen).sample(frac=1, random_state=TOHUM).reset_index(drop=True)


def main():
    # Ön denemede (pilot) LLM'lere sorulmuş 20 ipucu 300'lük alt kümeye alınmaz. Dosya yoksa seçim değişir,
    # bu yüzden sessizce atlanmaz.
    pilot = pd.read_csv(VERI / "pilot_ipuclari.csv").ipucu.tolist()
    satirlar = []
    for ad in ["dogrulama", "test"]:
        g = pd.read_parquet(ISLENMIS / f"{ad}.parquet")
        g["tur"] = g.ipucu.map(ipucu_turu)
        g["maske"] = [maske_olustur(c, k) for c, k in zip(g.cevap, g.kimlik)]
        g.to_parquet(ISLENMIS / f"{ad}.parquet", index=False)
        satirlar.append(g.tur.value_counts().rename(ad))
        if ad == "test":
            llm = llm_alt_kumesi(g, pilot_ipuclari=pilot)
            llm.insert(0, "no", range(1, len(llm) + 1))
            # 300 ipucunun türü elle denetlendi (sonuclar/elle_denetim_ipucu_turu.csv); örneklem kural türüne göre
            elle_yolu = SONUC / "elle_denetim_ipucu_turu.csv"
            elle = pd.read_csv(elle_yolu).set_index("kimlik").tur_elle if elle_yolu.exists() else pd.Series(dtype=str)
            llm["tur_elle"] = [elle.get(k, t) for k, t in zip(llm.kimlik, llm.tur)]
            llm[["no", "kimlik", "ipucu", "cevap", "uzunluk", "maske", "tur", "tur_elle", "gorulme", "uz_grup", "tarih"]] \
                .to_csv(ISLENMIS / "test_llm.csv", index=False)
            satirlar.append(llm.tur.value_counts().rename("test_llm"))
            print("LLM alt kümesi:", len(llm), "ipucu | pilotla çakışan çıkarıldı:", len(pilot) > 0)
            print(pd.crosstab(llm.gorulme, llm.uz_grup, margins=True))
    t = pd.concat(satirlar, axis=1).fillna(0).astype(int)
    t.index.name = "tür"
    (SONUC / "tablo_ipucu_turu.md").write_text(t.to_markdown() + "\n", encoding="utf-8")
    print(t.to_markdown())


if __name__ == "__main__":
    main()
