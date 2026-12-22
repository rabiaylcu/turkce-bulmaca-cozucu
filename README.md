# Türkçe Bulmaca Çözücü

*A Small Retrieval Model for Solving Turkish Crossword Clues, Compared with LLMs*

[Türkçe](#türkçe) | [English](#english)

---

## Türkçe

Bu depo, aşağıdaki çalışmanın kaynak kodunu, işlenmiş verisini ve sonuçlarını içerir:

> **Yolcu, R.** *Türkçe Bulmaca İpuçlarının Çözümünde Küçük Bir Getirme Modeli ile Büyük Dil Modellerinin Karşılaştırılması.* Karabük Üniversitesi, Yapay Zeka Mühendisliği yüksek lisans programı, Doğal Dil İşleme (BSM772) dersi projesi, 2026.

### Özet
Bir bulmaca ipucundan, harf sayısı belli olan cevabı bulan iki aşamalı bir çözücü geliştirilmiştir. İlk aşama eski ipuçlarından ve Vikisözlük'ten aday kelimeleri getirir, harf kısıtına uymayanları eler ve kalanları sıralar. İkinci aşamada BERTurk tabanlı bir model ilk 30 adayı ipucuyla birlikte okuyup yeniden puanlar. Çözücü 8 GB bellekli bir dizüstü bilgisayarda çalışır.

300 ipucunda ilk tahminin doğruluğu:

| Sistem | Yalnız harf sayısı (K1) | Harf sayısı + bilinen harfler (K2) |
|---|---|---|
| Kendi model | %68,3 | %94,7 |
| ChatGPT (en iyi büyük dil modeli) | %52,0 | %80,7 |

- **Veri:** 132.890 ipucu–cevap çifti (TAC) ve Türkçe Vikisözlük tanımları. Veri tarihe göre bölünmüştür; test kümesi 2021–2023 bulmacalarıdır (2.907 ipucu).
- **Karşılaştırma:** ChatGPT, Gemini ve Claude'un ücretsiz web sürümleri. Gönderilen mesajlar `03_KaynakKod/veri/llm_mesajlari/`, ham cevaplar `03_KaynakKod/veri/llm_cevaplari/` klasöründedir.
- **Sınır:** Cevabı eğitim verisinde hiç geçmeyen 44 ipucunda ChatGPT %52,3, kendi model %45,5 doğruluğa ulaşmıştır; fark anlamlı değildir.

### Klasör yapısı
```text
03_KaynakKod/            betikler (01–13)
03_KaynakKod/veri/       işlenmiş veri, büyük dil modellerine gönderilen mesajlar ve cevapları
03_KaynakKod/sonuclar/   sonuç tabloları, tahminler ve elle denetimler
03_KaynakKod/colab/      model eğitiminin çıktılı not defteri
04_Gorseller/            şekiller (sonu _en olanlar İngilizce)
```

Kurulum ve çalıştırma sırası: [`03_KaynakKod/README.md`](03_KaynakKod/README.md)

Ham veri ve eğitilmiş modeller boyutları nedeniyle depoda yoktur. Ham veriyi `01_veri_indir.py` indirir; modeller `06b_egit_ters.py` ve `06c_egit_kontrol.py` ile yeniden eğitilir.

### Lisans
Kod MIT lisansı ile paylaşılmıştır ([`LICENSE`](LICENSE)). Veriler kendi lisanslarına tabidir:
- TAC'tan türetilen ipuçları ve cevaplar (`veri/` ve `sonuclar/`): Zeinalipour vd. (2024), [Hugging Face](https://huggingface.co/datasets/Kamyar-zeinalipour/TAC), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Temizlenmiş ve bölünmüştür; ticari amaçla kullanılamaz.
- Vikisözlük'ten türetilen tanımlar (`veri/islenmis/sozluk.parquet`): Vikisözlük katkıcıları, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). 1 Aralık 2026 dökümünden ayıklanmıştır.

---

## English

This repository contains the source code, processed data and results of the following study:

> **Yolcu, R.** *Comparing a Small Retrieval Model with Large Language Models for Solving Turkish Crossword Clues.* Karabük University, Artificial Intelligence Engineering MSc program, Natural Language Processing (BSM772) course project, 2026.

### Summary
A two-stage solver finds the answer to a crossword clue when the length of the answer is known. The first stage retrieves candidate words from earlier clues and Wiktionary, removes those that break the letter constraint and ranks the rest. In the second stage, a BERTurk-based model reads the clue together with each of the top 30 candidates and rescores them. The solver runs on a laptop with 8 GB of memory.

Top-1 accuracy on 300 clues:

| System | Length only (C1) | Length + known letters (C2) |
|---|---|---|
| Our model | 68.3% | 94.7% |
| ChatGPT (best LLM) | 52.0% | 80.7% |

- **Data:** 132,890 clue–answer pairs (TAC) and Turkish Wiktionary definitions, split by date; the test set covers 2021–2023 puzzles (2,907 clues).
- **Comparison:** the free web versions of ChatGPT, Gemini and Claude. The prompts are in `03_KaynakKod/veri/llm_mesajlari/` and the raw answers in `03_KaynakKod/veri/llm_cevaplari/`.
- **Limitation:** on the 44 clues whose answer never appears in the training data, ChatGPT reached 52.3% and our model 45.5%; the difference is not significant.

### Folder structure
```text
03_KaynakKod/            scripts 01–13 ("source code")
03_KaynakKod/veri/       processed data, LLM prompts and LLM answers ("data")
03_KaynakKod/sonuclar/   result tables, predictions and manual checks ("results")
03_KaynakKod/colab/      training notebook with outputs
04_Gorseller/            figures (files ending in _en are in English)
```
File names, code comments and the detailed instructions in [`03_KaynakKod/README.md`](03_KaynakKod/README.md) are in Turkish. In the code, K1 and K2 are conditions C1 and C2.

Raw data and trained models are not included because of their size. `01_veri_indir.py` downloads the raw data; `06b_egit_ters.py` and `06c_egit_kontrol.py` retrain the models.

### License
The code is released under the MIT License ([`LICENSE`](LICENSE)). Data remain under their own licenses:
- Clues and answers derived from TAC (in `veri/` and `sonuclar/`): Zeinalipour et al. (2024), [Hugging Face](https://huggingface.co/datasets/Kamyar-zeinalipour/TAC), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Cleaned and split; no commercial use.
- Definitions derived from Wiktionary (`veri/islenmis/sozluk.parquet`): Wiktionary contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Extracted from the dump of 1 December 2026.
