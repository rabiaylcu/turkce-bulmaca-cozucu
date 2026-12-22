# Nitel örnekler (test_llm, 300 ipucu)

Kaynak: `ham_sonuclar.csv` (ilk tahminler) ve `tahminler/`. "Kendi" = cozucu_iki_asama. Maske: `_` bilinmeyen harf.

## A. Bulmaca diline özgü ipuçları (K1): kendi model doğru, üç BDM yanlış

| İpucu | Cevap | Kendi | ChatGPT | Gemini | Claude |
|---|---|---|---|---|---|
| Eski dilde rüzgar, esinti | RİH | RİH | YEL | SAB | SEBA |
| Halk dilinde yumruk | SUMSUK | SUMSUK | YUMRUK | YUMRUK | YUDUMRUK |
| Argoda peşin para | TİKO | TİKO | AVANS | PEŞİN | KAŞE |
| Hukuk | TÜZE | TÜZE | HUKUK | TÖRE | HAKK |

## B. Eğitimde hiç görülmemiş cevaplar (K1, 44 ipucu): 5'ini yalnız kendi model, 8'ini yalnız ChatGPT biliyor

| İpucu | Cevap | Kendi | ChatGPT |
|---|---|---|---|
| Kararından dönmeme | SEBAT | SEBAT | İNATÇI |
| Bir işi üstlenme | TAAHHÜT | TAAHHÜT | ÜSTLENİŞ |
| Halk dilinde ceylan | CEREN | CEREN | GAZAL |
| Yönetici | MÜDÜR | İDARE | MÜDÜR |
| Eleştiri | TENKİT | KRİTİK (geçerli alternatif) | TENKİT |
| Antlaşma | PAKT | AHİT (geçerli alternatif) | PAKT |
| Erzurum ilçesi | OLTU | OLUR (geçerli alternatif) | OLTU |

## C. Kısıt ihlalleri: BDM harf sayısına ya da bilinen harflere uymuyor

| Koşul | İpucu | İstenen | Cevap | BDM tahmini |
|---|---|---|---|---|
| K1 | Birleşme, birlik kurma | 7 harf | İTTİHAT | İTTİHA (Gemini) |
| K2 | Bir mantık oyunu | `__MA` | DAMA | SUDOKU (Claude) |
| K2 | Üflemeli bir çalgı | `_AG__` | FAGOT | KAVAL (Claude) |

Kendi model adayları kısıtla süzdüğü için hiç ihlal yapmaz.
