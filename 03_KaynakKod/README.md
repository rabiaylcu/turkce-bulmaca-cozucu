# Türkçe Bulmaca İpuçlarının Çözümünde Küçük Bir Getirme Modeli ile Büyük Dil Modellerinin Karşılaştırılması: Kaynak Kod

Rabia Yolcu · Doğal Dil İşleme (BSM772) dersi projesi.

Genel bilgi ve lisanslar: [ana sayfa](../README.md) · Şekiller: `../04_Gorseller/`

## Kurulum

Python 3.12 ile denendi (Apple M1, 8 GB bellek; GPU olarak MPS, yoksa CPU kullanılır). Son modeller Google Colab'da (Tesla T4) eğitildi.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Bütün komutlar bu klasörde (`03_KaynakKod/`) çalıştırılır.

## Veri ve lisanslar

| Kaynak | Lisans | Nasıl gelir |
|---|---|---|
| TAC (Zeinalipour vd., 2024), Hugging Face `Kamyar-zeinalipour/TAC`, sabit revizyon | CC BY-NC 4.0 (yalnız ticari olmayan kullanım) | `01_veri_indir.py` indirir ve SHA-256 ile doğrular |
| Türkçe Vikisözlük dökümü, 01.12.2026 | CC BY-SA 4.0 | `01_veri_indir.py` indirir ve SHA-1 ile doğrular |
| multilingual-e5-small (Wang vd., 2024), sabit revizyon | MIT | `06_egit.py` / `07_cozucu.py` Hugging Face'ten indirir |

`dbmdz/bert-base-turkish-cased` (BERTurk; Schweter, 2020; MIT) `06c_egit_kontrol.py` tarafından indirilir.

`veri/ham/` ve `modeller/` boyutları nedeniyle depoda yoktur; `veri/ham/` adım 1, `modeller/` adım 6b ve 6c ile oluşur. İşlenmiş veri ve ara tablolar depoda olduğundan adım 7b (`--bastan` olmadan), 9 ve 11 bunlar olmadan da çalışır.

`veri/ham/` içindeki dosyalar varsa yeniden indirilmez, yalnız sağlama toplamları denetlenir.

## Çalıştırma sırası

| Adım | Komut | Ne yapar | Ana çıktı |
|---|---|---|---|
| 1 | `python 01_veri_indir.py` | TAC'ı ve Vikisözlük dökümünü indirir, doğrular, Türkçe maddeleri çıkarır | `veri/ham/` |
| 2 | `python 02_temizle.py` | Türkçe büyük harf (i→İ, ı→I), şapka, harf dışı cevaplar, yinelenen satırlar; sözlük temizliği | `veri/islenmis/tac_temiz.parquet`, `sozluk.parquet`, `sonuclar/tablo1_veri.md` |
| 3 | `python 03_bol.py` | Tarihe göre bölme (eğitim: tarihsiz + ht 2018–19, doğrulama: ht 2020, test: ht 2021–23) ve ezber etiketleri | `veri/islenmis/{egitim,dogrulama,test}.parquet`, `sonuclar/tablo_bolme.md` |
| 4 | `python 04_ipucu_turu.py` | Kurallı ipucu türü, K2 maskeleri (%40 açık, sabit tohum), BDM'lere sorulan 300 ipucu | `veri/islenmis/test_llm.csv` |
| 5 | `python 05_tabanlar.py` ve `python 05_tabanlar.py --test` | Sıklık ve ezber tabanları | `sonuclar/tahminler/` |
| 6 | `python 06_egit.py` | Tek aşamalı sistemin gömme modeli (69.212 çift, 1 epok; M1'de yaklaşık 16 dk). Yalnız Tablo 2'deki tek aşamalı sistem satırları için gerekir | `modeller/e5s_ince_e1/` (depoda yok) |
| 6b | `python 06b_egit_ters.py --ad ters_42` | Son gömme modeli: ters çiftlerle 146.101 çift. `--tohum 1`, `--tohum 2` ve `--terssiz` Tablo 3 içindir | `modeller/ters_42/` |
| 6c | `python 06c_egit_kontrol.py` | Kontrol modeli: BERTurk çapraz kodlayıcı, 40.000 soru, 2 epok | `modeller/kontrol/` |
| 7 | aşağıya bakın | Tek aşamalı sistem: üç kanal + kısıt süzgeci + sıralayıcı, ablasyonlarla | `sonuclar/cozucu_*.csv`, `sonuclar/tahminler/` |
| 7b | `python 07b_iki_asama.py` ve `python 07b_iki_asama.py --test` | **Bildirideki kendi model:** ters çift kanalları + kontrol modeli, iki sıralayıcı | `sonuclar/cozucu_iki_asama_*.csv`, `sonuclar/tahminler/` |
| 8 | `python 08_llm_paketleri.py` | BDM'lere gönderilen 10 mesaj (5 paket × K1/K2) | `veri/llm_mesajlari/` |
| — | **elle** | Mesajlar ChatGPT, Gemini ve Claude web arayüzlerine (ücretsiz hesap, gizli sohbet, her paket yeni sohbet) yapıştırıldı; cevaplar değiştirilmeden kaydedildi | `veri/llm_cevaplari/<model>/K{1,2}_paket{1..5}.txt` |
| 9 | `python 09_cevap_ayristir.py` | BDM cevaplarını ayrıştırır | `veri/llm_cevaplari/ayristirilmis.csv`, `sonuclar/ayristirma_raporu.json` |
| 10 | `python 10_suzgec.py` | BDM cevapları, kısıt süzgeci ve birleştirme denemesi (RRF, k = 60) | `sonuclar/tahminler/`, `sonuclar/birlestirme_denemesi.csv` |
| 11 | `python 11_degerlendir.py` | Bütün sistemler: ilk-1/3/5, eşleştirilmiş bootstrap GA (aynı kümedeki bütün sistemler aynı yeniden örneklemleri kullanır), McNemar + Holm, hata türleri, kırılımlar | `sonuclar/ozet_sonuclar.csv`, `ham_sonuclar.csv`, `kirilimlar.csv`, `mcnemar.csv`, `tablo2–5_*.md` |
| 12 | `python 12_sekiller.py` | Şekiller (TR ve EN) | `../04_Gorseller/` |
| 13 | `python 13_sayi_denetimi.py` | Bildirideki 312 sayıyı sonuç dosyalarından yeniden hesaplar ve iki bildiride arar. Bildiri dosyaları (`../01_Bildiri/`) depoda olmadığından burada çalışmaz; son çıktısı yandadır | `sonuclar/sayi_denetimi.txt` |

Adım 7, dört çalıştırmadır (ince ayarsız model ablasyon içindir):

```bash
python 07_cozucu.py                      # hazır e5-small, doğrulama (5 katlı çapraz doğrulama)
python 07_cozucu.py --test               # hazır e5-small, test
python 07_cozucu.py --model modeller/e5s_ince_e1 --etiket ince          # ince ayarlı, doğrulama
python 07_cozucu.py --model modeller/e5s_ince_e1 --etiket ince --test   # ince ayarlı, test (tek aşamalı sistem)
```

Adım 7 için önce adım 6 çalıştırılmalıdır; tek aşamalı sistemin modeli yer kaplamaması için depoya konmadı, tahminleri
`sonuclar/tahminler/` içindedir.

Adım 7b, aday özelliklerini ve kontrol modeli puanlarını `veri/ozellikler/` klasöründeki ara tablolardan okur ve birkaç
saniyede biter. `--bastan` seçeneği bunları iki modelle yeniden hesaplar (M1'de yaklaşık bir saat). Gömmeler `onbellek/`
klasörüne yazılır (depoda yok). Farklı donanımda yeniden hesaplanan puanlar çok küçük farklar gösterebilir ve
sonuçlar birkaç ipucu oynayabilir; doğrulamada Colab ile M1 arasındaki fark en çok 0,3 puandır (genel ilk-1).

**Test kümesinin kullanımı:** 10.12.2026'da tek aşamalı, 22.12.2026'da iki aşamalı sistemle birer kez. İki aşamalı sistemin
ayarları yalnız doğrulamayla seçildi.

**Eğitim not defteri:** `colab/Bulmaca_Egitim.ipynb`, son modellerin Colab'daki eğitimini çıktılarıyla gösterir
(yaklaşık 2 saat). 06b ve 06c, orada çalışan eğitim kodunun düzenlenmiş hâlidir.

Testler: `python -m pytest testler`

## Elle hazırlanan dosyalar

Bu dosyalar bir betikle üretilmez. Betikler onları girdi olarak okur.

- `veri/pilot_ipuclari.csv`: ön denemede BDM'lere sorulmuş 20 ipucu. Adım 4 bunları 300'lük alt kümeye almaz.
- `veri/llm_cevaplari/<model>/*.txt`: BDM'lerin ham cevapları (10.12.2026).
- `sonuclar/elle_denetim_ipucu_turu.csv`: 300 ipucunun türü elle denetlendi (18 düzeltme, kural doğruluğu %94,0).
- `sonuclar/gecerli_alternatif.csv`: veri kümesindeki cevaptan farklı ama ipucuna uyan ilk tahminler
  (BDM asistanı yardımıyla etiketlendi; 542–604 numaralı 63 satır iki aşamalı sistem için sonradan eklendi). `11_degerlendir.py` bunları "geçerli alternatif" sayar.
- `sonuclar/elle_denetim_alternatif.csv` ve `_ozet.txt`: bu etiketlerin 50 maddelik kör örneklemle denetimi
  (n = 46, uyum %95,7, Cohen κ = 0,91).
- `sonuclar/nitel_ornekler.md`: bildirideki örneklerin seçildiği nitel inceleme.

## Bildiri ile eşleşme

| Bildiri | Dosya |
|---|---|
| Tablo 1 | `sonuclar/tablo_bolme.md`, `bolme_ozeti.json`, `temizlik_ozeti.json` |
| Tablo 2 | `sonuclar/ozet_sonuclar.csv` (küme `test`), `kirilimlar.csv` |
| Tablo 3 | `sonuclar/tekrar_deneyleri_dogrulama.csv` |
| Tablo 4 | `sonuclar/ozet_sonuclar.csv` (küme `test_llm`) |
| Tablo 5 | `sonuclar/tablo4_hata_turleri.md` |
| Tablo 6 | `sonuclar/ham_sonuclar.csv` (K1 ilk tahminler) |
| İşe yaramayan denemeler | `sonuclar/ise_yaramayan_denemeler.csv`, `birlestirme_denemesi.csv` |
| p değerleri | `sonuclar/mcnemar.csv` |
| Şekil 1–4 | `04_Gorseller/sekil1`, `sekil2`, `sekil3`, `sekil4_ezber_duzeyi` (`sunum_hata_turleri` yalnız sunumda) |

Sistem adları: `cozucu_iki_asama` = kendi model; `cozucu_ters_hgb` = yalnız birinci aşama (ters çiftli);
`cozucu_ince_tum_hgb` = tek aşamalı sistem; `llm_<model>` = BDM'nin ham cevabı; `suzgec_<model>` = süzgeçten geçmiş cevabı; `ezber`, `siklik` = tabanlar.

## Klasör yapısı

```
ortak.py            yollar, Türkçe büyük/küçük harf, normalleştirme, kısıt süzgeci, ölçütler
0N_*.py             adımlar (yukarıdaki tablo)
testler/            pytest birim testleri
veri/ham/           indirilen ham veri (adım 1)
veri/islenmis/      temizlenmiş ve bölünmüş veri (adım 2–4)
veri/llm_mesajlari/ BDM'lere gönderilen mesajlar ve paket → ipucu eşlemesi
veri/llm_cevaplari/ BDM cevapları (ham) ve ayrıştırılmış hali
modeller/           ters_42: gömme modeli (6b), kontrol: kontrol modeli (6c)
veri/ozellikler/    aday özellikleri ve model puanları (adım 7b)
colab/              eğitimin çıktılı not defteri
ters.py             ters çiftler, özellik listeleri, aday metni
onbellek/           gömme önbelleği (adım 7 oluşturur; depoda yok)
sonuclar/           bütün sonuç tabloları, tahminler ve elle denetimler
```
