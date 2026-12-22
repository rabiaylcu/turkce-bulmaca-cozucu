"""Adım 8: LLM'lere (ChatGPT, Gemini, Claude; web arayüzü) gönderilecek mesaj dosyaları.

300 ipucu (test_llm.csv) 5 pakete bölünür (60'ar). İki koşul:
  K1: ipucu + harf sayısı             → sıralı en olası 3 cevap
  K2: ipucu + harf sayısı + açık harfler → tek cevap
Her paket ayrı ve YENİ bir sohbette gönderilir.

Çıktılar: veri/llm_mesajlari/K{1,2}_paket{1..5}.txt, veri/llm_mesajlari/eslesme.csv (paket, sıra → kimlik)
          veri/llm_cevaplari/{chatgpt,gemini,claude}/  (cevaplar buraya, aynı dosya adıyla)
"""
import pandas as pd

from ortak import ISLENMIS, VERI

PAKET = 60
MODELLER = ["chatgpt", "gemini", "claude"]

GIRIS = {
    "K1": """Türkçe bir gazete bulmacasından {n} ipucu veriyorum. Her ipucunun yanında cevabın harf sayısı var.
Her ipucu için harf sayısına uyan, en olası 3 cevabı en olasıdan başlayarak yaz.

Kurallar:
- Cevaplar Türkçe büyük harflerle, boşluksuz yazılsın (ör. KARIŞ, İNŞAAT).
- Her satır şu biçimde olsun: numara. CEVAP1, CEVAP2, CEVAP3
- Açıklama, başlık veya başka bir metin yazma. Bilmediğin ipucunu da tahminle doldur, satır atlama.

İpuçları:
""",
    "K2": """Türkçe bir gazete bulmacasından {n} ipucu veriyorum. Her ipucunun yanında cevabın harf sayısı ve
bulmacada kesişen kelimelerden bilinen harfler var (_ bilinmeyen harf).
Her ipucu için harf sayısına ve bilinen harflere uyan tek bir cevap yaz.

Kurallar:
- Cevap Türkçe büyük harflerle, boşluksuz yazılsın (ör. KARIŞ, İNŞAAT).
- Her satır şu biçimde olsun: numara. CEVAP
- Açıklama, başlık veya başka bir metin yazma. Bilmediğin ipucunu da tahminle doldur, satır atlama.

İpuçları:
""",
}


def satir(sira, s, kosul):
    if kosul == "K1":
        return f"{sira}. {s.ipucu} ({s.uzunluk} harf)"
    return f"{sira}. {s.ipucu} ({s.uzunluk} harf): {' '.join(s.maske)}"


def main():
    llm = pd.read_csv(ISLENMIS / "test_llm.csv").sort_values("no")
    hedef = VERI / "llm_mesajlari"
    hedef.mkdir(parents=True, exist_ok=True)
    eslesme = []
    for p in range(len(llm) // PAKET):
        g = llm.iloc[p * PAKET:(p + 1) * PAKET]
        for kosul in ["K1", "K2"]:
            govde = "\n".join(satir(i + 1, s, kosul) for i, s in enumerate(g.itertuples()))
            (hedef / f"{kosul}_paket{p + 1}.txt").write_text(GIRIS[kosul].format(n=len(g)) + govde + "\n",
                                                             encoding="utf-8")
        eslesme += [{"paket": p + 1, "sira": i + 1, "kimlik": k} for i, k in enumerate(g.kimlik)]
    pd.DataFrame(eslesme).to_csv(hedef / "eslesme.csv", index=False)
    for m in MODELLER:
        (VERI / "llm_cevaplari" / m).mkdir(parents=True, exist_ok=True)
    print(f"{len(llm)} ipucu → {len(llm) // PAKET} paket × 2 koşul = {2 * (len(llm) // PAKET)} mesaj dosyası: {hedef}")


if __name__ == "__main__":
    main()
