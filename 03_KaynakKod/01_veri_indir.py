"""Adım 1: TAC bulmaca verisini ve Vikisözlük dökümünü indirir, sağlama toplamlarını doğrular,
Vikisözlük'ün Türkçe bölümlerinden ham tanımları çıkarır.

Çıktılar:
  veri/ham/tac.parquet
  veri/ham/trwiktionary-20261201-pages-articles.xml.bz2
  veri/ham/vikisozluk_ham.jsonl   ({"madde": ..., "tanimlar": [ham wiki metni, ...]})
"""
import bz2
import hashlib
import json
import re
import shutil
import urllib.request

from huggingface_hub import hf_hub_download

from ortak import (HAM, TAC_DOSYA, TAC_REPO, TAC_REVIZYON, TAC_SHA256,
                   VIKISOZLUK_URL)

VIKISOZLUK_SHA1 = "7cc127eaa2807925405ec9ef8e28b3ec3ab40964"


def ozet(yol, algo):
    h = hashlib.new(algo)
    with open(yol, "rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            h.update(parca)
    return h.hexdigest()


def tac_indir():
    hedef = HAM / "tac.parquet"
    if not hedef.exists():
        yol = hf_hub_download(TAC_REPO, TAC_DOSYA, repo_type="dataset", revision=TAC_REVIZYON)
        shutil.copy(yol, hedef)
    assert ozet(hedef, "sha256") == TAC_SHA256, "TAC SHA-256 uyuşmuyor"
    print("TAC tamam:", hedef)


def vikisozluk_indir():
    hedef = HAM / VIKISOZLUK_URL.rsplit("/", 1)[1]
    if not hedef.exists():
        istek = urllib.request.Request(VIKISOZLUK_URL, headers={"User-Agent": "ddi-proje/1.0"})
        with urllib.request.urlopen(istek) as r, open(hedef, "wb") as f:
            shutil.copyfileobj(r, f)
    assert ozet(hedef, "sha1") == VIKISOZLUK_SHA1, "Vikisözlük SHA-1 uyuşmuyor"
    print("Vikisözlük dökümü tamam:", hedef)
    return hedef


_TR_BASLIK = re.compile(r"^==\s*(?:\{\{Dil\|)?Türkçe(?:\}\})?\s*==\s*$", re.M)
_DIL_BASLIK = re.compile(r"^==[^=].*==\s*$", re.M)


def turkce_tanimlar(metin):
    """Sayfa metninden Türkçe bölümünün '#' ile başlayan tanım satırlarını döndürür."""
    m = _TR_BASLIK.search(metin)
    if not m:
        return []
    kalan = metin[m.end():]
    son = _DIL_BASLIK.search(kalan)
    bolum = kalan[: son.start()] if son else kalan
    return [s[1:].strip() for s in bolum.split("\n")
            if s.startswith("#") and not s.startswith(("#:", "#*", "##"))]


def vikisozluk_cikar(dokum):
    hedef = HAM / "vikisozluk_ham.jsonl"
    n = 0
    baslik = ad_alani = None
    metin_icinde, tampon = False, []
    with bz2.open(dokum, "rt", encoding="utf-8") as f, open(hedef, "w", encoding="utf-8") as out:
        for satir in f:
            s = satir.strip()
            if s.startswith("<title>"):
                baslik = s[7:-8]
            elif s.startswith("<ns>"):
                ad_alani = s
            elif "<text" in satir:
                metin_icinde, tampon = "</text>" not in satir, [satir]
            elif metin_icinde:
                tampon.append(satir)
                metin_icinde = "</text>" not in satir
            if not metin_icinde and tampon:
                metin = re.sub(r"^\s*<text[^>]*>", "", "".join(tampon))
                tampon = []
                if ad_alani != "<ns>0</ns>":
                    continue
                tanimlar = turkce_tanimlar(metin)
                if tanimlar:
                    out.write(json.dumps({"madde": baslik, "tanimlar": tanimlar}, ensure_ascii=False) + "\n")
                    n += 1
    print(f"Vikisözlük: {n} tanımlı Türkçe madde → {hedef}")


if __name__ == "__main__":
    HAM.mkdir(parents=True, exist_ok=True)
    tac_indir()
    vikisozluk_cikar(vikisozluk_indir())
