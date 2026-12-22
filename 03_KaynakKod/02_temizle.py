"""Adım 2: TAC ve Vikisözlük verisini temizler, Tablo 1 (veri istatistikleri) üretir.

Çıktılar:
  veri/islenmis/tac_temiz.parquet
  veri/islenmis/sozluk.parquet          (cevap biçiminde madde, temiz tanım listesi)
  sonuclar/tablo1_veri.md, sonuclar/temizlik_ozeti.json
"""
import html
import json
import re

import pandas as pd

from ortak import (HAM, ISLENMIS, SONUC, cevap_normal, gecerli_cevap,
                   ipucu_normal, tr_buyuk, tr_kucuk)

# ---------------------------------------------------------------- TAC

_NEDIR = re.compile(r"\s*\bnedir\b\s*\??\s*$", re.I)
_RESIM = re.compile(r"\b(?:gördüğünüz|resimdeki|fotoğraftaki|görseldeki)\b", re.I)


def ipucu_temizle(s: str) -> str:
    s = re.sub(r"\s+", " ", str(s)).strip()
    s = _NEDIR.sub("", s).strip()
    s = re.sub(r"\s*\.$", "", s).strip()
    kelimeler = [k for k in s.split() if k[:1].isalpha()]
    # "Erdemli, Üstün, Parlak" gibi her kelimesi büyük harfli ipuçlarını cümle düzenine çevir
    if len(kelimeler) >= 3 and all(k[0].isupper() for k in kelimeler):
        s = tr_kucuk(s)
        s = tr_buyuk(s[0]) + s[1:]
    return s


def tarih_coz(kaynak: str, tarih: str):
    """ht: yyyy/aa/gg gerçek yayın tarihi. bs: tek değer (toplama tarihi), bc: Unknown → tarih yok."""
    if kaynak != "ht":
        return pd.NaT
    return pd.to_datetime(tarih, format="%Y/%m/%d", errors="coerce")


def tac_temizle():
    df = pd.read_parquet(HAM / "tac.parquet")
    oz = {"ham_satir": len(df)}
    df = df.rename(columns={"answer": "cevap_ham", "clue": "ipucu_ham", "Source": "kaynak", "Date": "tarih_ham"})
    df["kimlik"] = range(len(df))
    df["cevap"] = df.cevap_ham.map(cevap_normal)
    df["ipucu"] = df.ipucu_ham.map(ipucu_temizle)

    harf_disi = ~df.cevap.map(gecerli_cevap)
    oz["cikarilan_harf_disi_cevap"] = int(harf_disi.sum())
    bos = df.ipucu.str.len() == 0
    oz["cikarilan_bos_ipucu"] = int((bos & ~harf_disi).sum())
    df = df[~harf_disi & ~bos].copy()

    df["uzunluk"] = df.cevap.str.len()
    df["tarih"] = [tarih_coz(k, t) for k, t in zip(df.kaynak, df.tarih_ham)]
    df["yil"] = df.tarih.dt.year.astype("Int64")
    df["ipucu_norm"] = df.ipucu.map(ipucu_normal)
    df["resimli"] = df.ipucu.str.contains(_RESIM)
    # cevap ipucunun içinde kelime olarak geçiyorsa (ör. "...kazanan JESSE") ipucu cevabı ele veriyor
    df["cevap_ipucunda"] = [c in tr_buyuk(i).split() or c in re.sub(r"[^\w]", " ", tr_buyuk(i)).split()
                            for c, i in zip(df.cevap, df.ipucu)]

    # Tekrarlar: bc büyük ölçüde bs'nin "Nedir?" eklenmiş kopyası. bs/bc kendi içinde tek havuzda,
    # ht ise yayın günü başına tekilleştirilir. ht'nin farklı günlerde tekrar sorduğu ipuçları
    # korunur (ezber analizi bunlara bakar); bölme adımı etiketler.
    df["kaynaklar"] = df.groupby(["ipucu_norm", "cevap"]).kaynak.transform(lambda s: "+".join(sorted(set(s))))
    df["havuz"] = df.kaynak.where(df.kaynak == "ht", "bs/bc")
    df["gun"] = df.tarih.dt.strftime("%Y-%m-%d").fillna("-")
    once = len(df)
    df = df.sort_values("kimlik").drop_duplicates(["havuz", "gun", "ipucu_norm", "cevap"])
    oz["birlestirilen_tekrar"] = once - len(df)
    oz["temiz_satir"] = len(df)
    oz["resimli_ipucu"] = int(df.resimli.sum())
    oz["cevap_ipucunda"] = int(df.cevap_ipucunda.sum())

    sutunlar = ["kimlik", "ipucu", "cevap", "uzunluk", "kaynak", "tarih", "yil",
                "ipucu_norm", "resimli", "cevap_ipucunda", "kaynaklar", "ipucu_ham", "cevap_ham"]
    df[sutunlar].to_parquet(ISLENMIS / "tac_temiz.parquet", index=False)
    return df, oz


# ---------------------------------------------------------------- Vikisözlük

_CEKIM_SABLON = {"tr-ünlü-çekimi", "tr-ma/me-çekim", "tr-çekim", "çekim", "tr-çekim:m1", "hâl", "ad-hâl",
                 "eylem-hâl", "mastarı", "çoğul ad", "çoğul isim", "yanlış yazım", "imla hatası", "alternatif",
                 "farklı"}
_ETIKET_SABLON = {"t", "terim", "Terim", "k", "ağız", "mecaz", "köken"}


def _sablon(m):
    parcalar = [p.strip() for p in m.group(1).split("|")]
    ad, argumanlar = parcalar[0], [p for p in parcalar[1:] if "=" not in p and p]
    if ad in _ETIKET_SABLON:
        etiket = ", ".join(argumanlar) if ad != "ağız" else "halk ağzı"
        if ad == "mecaz":
            etiket = "mecaz"
        return f"({etiket}) " if etiket else ""
    if ad in {"eş anlamlı", "özel ad", "kısaltma"}:
        return ", ".join(argumanlar)
    return ""


def tanim_temizle(s: str):
    s = html.unescape(s.replace("</text>", ""))
    sablonlar = {p.split("|")[0].strip() for p in re.findall(r"\{\{([^}]*)\}\}", s)}
    if sablonlar & _CEKIM_SABLON or re.search(r"\bçekimi\s*$", s):
        return None
    s = re.sub(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>", "", s, flags=re.S)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"\{\{([^{}]*)\}\}", _sablon, s)
    s = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", s)
    s = s.replace("'''", "").replace("''", "")
    s = re.sub(r"\s+", " ", s).strip(" ;:,")
    s = re.sub(r"(\([^)]*\)) \1", r"\1", s)
    return s if len(re.sub(r"\(.*?\)", "", s).strip()) >= 3 else None


def sozluk_temizle():
    kayitlar = {}
    toplam = 0
    with open(HAM / "vikisozluk_ham.jsonl", encoding="utf-8") as f:
        for satir in f:
            r = json.loads(satir)
            toplam += 1
            anahtar = cevap_normal(r["madde"]).replace(" ", "").replace("-", "")
            if not gecerli_cevap(anahtar):
                continue
            tanimlar = [t for t in map(tanim_temizle, r["tanimlar"]) if t]
            if tanimlar:
                kayit = kayitlar.setdefault(anahtar, {"cevap": anahtar, "maddeler": [], "tanimlar": []})
                kayit["maddeler"].append(r["madde"])
                kayit["tanimlar"].extend(t for t in tanimlar if t not in kayit["tanimlar"])
    sz = pd.DataFrame(kayitlar.values())
    sz["uzunluk"] = sz.cevap.str.len()
    sz.to_parquet(ISLENMIS / "sozluk.parquet", index=False)
    return sz, {"vikisozluk_ham_madde": toplam, "sozluk_temiz_cevap": len(sz),
                "sozluk_tanim_sayisi": int(sz.tanimlar.map(len).sum())}


# ---------------------------------------------------------------- Tablo 1

def tablo1(df, sz, oz):
    kapsam_cevap = df.cevap.drop_duplicates().isin(set(sz.cevap)).mean()
    kapsam_satir = df.cevap.isin(set(sz.cevap)).mean()
    oz["sozluk_kapsami_benzersiz_cevap"] = round(float(kapsam_cevap), 4)
    oz["sozluk_kapsami_satir"] = round(float(kapsam_satir), 4)
    satirlar = []
    for ad, g in [("bs", df[df.kaynak == "bs"]), ("bc", df[df.kaynak == "bc"]),
                  ("ht (Habertürk)", df[df.kaynak == "ht"]), ("Toplam", df)]:
        satirlar.append({
            "Kaynak": ad, "İpucu–cevap": len(g), "Benzersiz cevap": g.cevap.nunique(),
            "Ort. cevap uzunluğu": round(g.uzunluk.mean(), 2),
            "Tarih": (f"{g.tarih.min():%Y-%m}–{g.tarih.max():%Y-%m}" if g.tarih.notna().any() else "yok"),
            "Sözlükte cevabı olan": f"%{100 * g.cevap.isin(set(sz.cevap)).mean():.1f}"})
    t = pd.DataFrame(satirlar)
    (SONUC / "tablo1_veri.md").write_text(t.to_markdown(index=False) + "\n", encoding="utf-8")
    return t


if __name__ == "__main__":
    ISLENMIS.mkdir(parents=True, exist_ok=True)
    SONUC.mkdir(parents=True, exist_ok=True)
    df, oz = tac_temizle()
    sz, oz_sz = sozluk_temizle()
    oz.update(oz_sz)
    t = tablo1(df, sz, oz)
    (SONUC / "temizlik_ozeti.json").write_text(json.dumps(oz, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(oz, ensure_ascii=False, indent=2))
    print(t.to_markdown(index=False))
