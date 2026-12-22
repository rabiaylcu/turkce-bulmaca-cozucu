"""Adım 9: Web arayüzünden alınan LLM cevaplarını ayrıştırır.

Girdi : veri/llm_cevaplari/<model>/K{1,2}_paket{1..5}.txt  (cevap metni olduğu gibi, değiştirilmeden)
Çıktı : veri/llm_cevaplari/ayristirilmis.csv
        model, kosul, paket, sira, kimlik, ham, adaylar (| ile ayrılmış, normalleştirilmiş, tekrarsız)
        sonuclar/ayristirma_raporu.json (eksik / fazla / okunamayan satırlar)

Tanınan biçimler: "12. A, B, C" · "12) A" · "**12.** A / B" · "12 - A; B" ; markdown işaretleri,
parantez içi açıklamalar ve harf dışı karakterler atılır. K2'de yalnızca ilk cevap alınır.
"""
import json
import re

import pandas as pd

from ortak import SONUC, VERI, cevap_normal, gecerli_cevap

MODELLER = ["chatgpt", "gemini", "claude"]
_SATIR = re.compile(r"^\s*[\*\-#>\s]*(\d{1,2})\s*[\.\):\-–]\s*(.*?)\s*$")


def aday_temizle(parca: str) -> str:
    parca = re.sub(r"\(.*?\)|\[.*?\]", " ", parca)
    parca = re.sub(r"[*_`\"'’“”]", "", parca)
    return re.sub(r"[^A-Za-zÇĞİÖŞÜÂÎÛçğıöşüâîû]", "", cevap_normal(parca))


def satir_ayristir(govde: str, kosul: str):
    adaylar = []
    for parca in re.split(r"[,;/]|\s+veya\s+|\s+ya da\s+", govde):
        a = aday_temizle(parca)
        if a and gecerli_cevap(a) and a not in adaylar:
            adaylar.append(a)
    return adaylar[:1] if kosul == "K2" else adaylar[:3]


def dosya_ayristir(yol, kosul):
    sonuc, okunamayan = {}, []
    for satir in yol.read_text(encoding="utf-8").splitlines():
        m = _SATIR.match(satir)
        if not m:
            if satir.strip():
                okunamayan.append(satir.strip())
            continue
        sira = int(m.group(1))
        if sira in sonuc:  # "devam et" sonrası tekrar eden numara: ilkini tut
            continue
        sonuc[sira] = (m.group(2), satir_ayristir(m.group(2), kosul))
    # Numarasız liste: hiç numaralı satır yoksa ve boş olmayan satır sayısı tam 60 ise sırayla numaralanır.
    if not sonuc and len(okunamayan) == 60:
        sonuc = {i: (s, satir_ayristir(s, kosul)) for i, s in enumerate(okunamayan, 1)}
        okunamayan = []
    return sonuc, okunamayan


def main():
    eslesme = pd.read_csv(VERI / "llm_mesajlari" / "eslesme.csv")
    satirlar, rapor = [], {}
    for model in MODELLER:
        for yol in sorted((VERI / "llm_cevaplari" / model).glob("K*_paket*.txt")):
            kosul, paket = yol.stem.split("_paket")
            paket = int(paket)
            sonuc, okunamayan = dosya_ayristir(yol, kosul)
            beklenen = eslesme[eslesme.paket == paket]
            eksik = sorted(set(beklenen.sira) - set(sonuc))
            fazla = sorted(set(sonuc) - set(beklenen.sira))
            bos = [s for s, (_, a) in sonuc.items() if not a]
            rapor[f"{model}/{yol.stem}"] = {"satir": len(sonuc), "eksik": eksik, "fazla": fazla,
                                           "bos_cevap": bos, "okunamayan": okunamayan[:10]}
            for r in beklenen.itertuples():
                ham, aday = sonuc.get(r.sira, ("", []))
                satirlar.append({"model": model, "kosul": kosul, "paket": paket, "sira": r.sira,
                                 "kimlik": r.kimlik, "ham": ham, "adaylar": "|".join(aday)})
    df = pd.DataFrame(satirlar)
    df.to_csv(VERI / "llm_cevaplari" / "ayristirilmis.csv", index=False)
    (SONUC / "ayristirma_raporu.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in rapor.items():
        sorun = {a: b for a, b in v.items() if a != "satir" and b}
        print(f"{k:22s} {v['satir']:3d} satır", "✓" if not sorun else f"⚠ {sorun}")
    return df


if __name__ == "__main__":
    main()
