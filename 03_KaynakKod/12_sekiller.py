"""Adım 12: Bildiri şekilleri → 04_Gorseller/ (PNG, 300 dpi).

Ş1 yöntem akışı · Ş2 ana sonuçlar (%95 GA) · Ş3 ipucu türü × sistem ısı haritası · Ş4 ezber düzeyi
(sekil4_ezber_duzeyi) · ayrıca sunum için hata türleri çubuğu (sunum_hata_turleri; bildiride Tablo 5)

Girdi: sonuclar/ozet_sonuclar.csv, ham_sonuclar.csv (11_degerlendir.py çıktıları).
Dil: Türkçe şekiller sekilN_*.png, İngilizce şekiller sekilN_*_en.png (`--dil en`; varsayılan ikisi de).
Renkler: sabit sırayla atanmış kategorik palet (renk körlüğü denetiminden geçti); her seri adıyla etiketlenir.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from ortak import GORSEL, SONUC  # noqa: E402

DIL = "tr"
CEVIRI = {  # Türkçe → İngilizce
    "Kendi model": "Our model",
    "Tanım": "Definition", "Eş anlam": "Synonym", "Kategori": "Category", "Özel ad": "Proper noun",
    "Kısaltma/simge": "Abbreviation/symbol", "Eski dil": "Archaic", "Argo/halk dili": "Slang/colloquial",
    "Aynı ipucu": "Same clue", "Yalnız cevap": "Answer only", "Görülmemiş": "Unseen",
    "İpucu\n+ harf sayısı\n(+ bilinen harfler)": "Clue\n+ length\n(+ known letters)",
    "TF-IDF\n(ipucu ↔ ipucu)": "TF-IDF\n(clue ↔ clue)", "e5 gömme*\n(ipucu ↔ ipucu)": "e5 embedding*\n(clue ↔ clue)",
    "e5 gömme*\n(ipucu ↔ sözlük)": "e5 embedding*\n(clue ↔ dictionary)",
    "Kısıt süzgeci\n+ en sık adaylar": "Constraint filter\n+ frequent\nanswers",
    "e5 gömme*\n(ipucu ↔ ters çift)": "e5 embedding*\n(clue ↔ reversed)",
    "1. sıralayıcı\n(karar ağaçları)\nilk 30 aday": "Reranker 1\n(boosted trees)\ntop 30",
    "Kontrol modeli\n(BERTurk): ipucu\n+ aday metni": "Cross-encoder\n(BERTurk): clue\n+ candidate text",
    "2. sıralayıcı\n(karar ağaçları)": "Reranker 2\n(boosted trees)",
    "Sıralı\naday listesi": "Ranked\ncandidate list",
    "* ince ayarlı multilingual-e5-small": "* fine-tuned multilingual-e5-small",
    "K1: yalnız harf sayısı": "C1: length only", "K2: + bilinen harfler": "C2: + known letters",
    "İlk-1 doğruluk (%), %95 güven aralığı": "Top-1 accuracy (%), 95% CI",
    "ilk-1 doğruluk (%)": "top-1 accuracy (%)", "İlk-1 doğruluk (%)": "Top-1 accuracy (%)",
    "Doğru": "Correct", "Geçerli alternatif": "Valid alternative", "Yanlış": "Wrong",
    "Yanlış (+ Türkçe karakter)": "Wrong (+ Turkish character)",
    "Kısıt ihlali (uzunluk/harf)": "Constraint violation (length/letters)",
    "İlk tahminlerin oranı (%)": "Share of first guesses (%)", "K1": "C1", "K2": "C2",
}


def _(s):
    return CEVIRI.get(s, s) if DIL == "en" else s


def sayi(v):
    return f"{v:.1f}" if DIL == "en" else f"{v:.1f}".replace(".", ",")


KENDI = "cozucu_iki_asama"
SISTEM = {  # sistem → (görünen ad, renk). Renk varlığa bağlıdır, sıraya değil.
    KENDI: ("Kendi model", "#257de0"),
    "llm_chatgpt": ("ChatGPT", "#f47230"),
    "llm_gemini": ("Gemini", "#00b894"),
    "llm_claude": ("Claude", "#f2a600"),
}
METIN, IKINCIL, IZGARA = "#191919", "#666666", "#e6e6e6"
TUR_AD = {"tanim": "Tanım", "es_anlam": "Eş anlam", "kategori": "Kategori", "ozel_ad": "Özel ad",
          "kisaltma_simge": "Kısaltma/simge", "eski_dil": "Eski dil", "argo_halk": "Argo/halk dili"}
GORULME_AD = {"ayni_ipucu": "Aynı ipucu", "cevap_goruldu": "Yalnız cevap", "gorulmemis": "Görülmemiş"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": IKINCIL, "axes.labelcolor": METIN,
    "xtick.color": IKINCIL, "ytick.color": IKINCIL, "text.color": METIN, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": IZGARA, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def kaydet(fig, ad):
    GORSEL.mkdir(exist_ok=True)
    ad = f"{ad}_en" if DIL == "en" else ad
    fig.savefig(GORSEL / f"{ad}.png")
    plt.close(fig)
    print("→", GORSEL / f"{ad}.png")


def sekil1_akis():
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_axis_off(); ax.set_xlim(-0.05, 10.55); ax.set_ylim(-0.55, 4.4)
    G, Y, A = 1.52, 0.9, 1.8  # kutu genişliği, yüksekliği, sütun aralığı
    x = [i * A for i in range(6)]
    satir = [3.45, 2.3, 1.15, 0.0]
    orta = (satir[0] + satir[-1]) / 2
    kutular = [(x[0], orta, "İpucu\n+ harf sayısı\n(+ bilinen harfler)", 0),
               (x[1], satir[0], "TF-IDF\n(ipucu ↔ ipucu)", 1),
               (x[1], satir[1], "e5 gömme*\n(ipucu ↔ ipucu)", 1),
               (x[1], satir[2], "e5 gömme*\n(ipucu ↔ sözlük)", 1),
               (x[1], satir[3], "e5 gömme*\n(ipucu ↔ ters çift)", 1),
               (x[2], orta, "Kısıt süzgeci\n+ en sık adaylar", 0),
               (x[3], orta, "1. sıralayıcı\n(karar ağaçları)\nilk 30 aday", 0),
               (x[4], orta, "Kontrol modeli\n(BERTurk): ipucu\n+ aday metni", 2),
               (x[5], orta, "2. sıralayıcı\n(karar ağaçları)", 0),
               (x[5], satir[3], "Sıralı\naday listesi", 0)]
    for bx, by, t, tur in kutular:
        ax.add_patch(FancyBboxPatch((bx, by), G, Y, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=("#f3f3f3", "#cce3fd", "#fde3d3")[tur], ec=IKINCIL, lw=0.8))
        ax.text(bx + G / 2, by + Y / 2, _(t), ha="center", va="center", fontsize=6.1)

    def ok(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9,
                                     color=IKINCIL, lw=0.8, shrinkA=2, shrinkB=2))
    m = orta + Y / 2
    for y in satir:
        ok(x[0] + G, m, x[1], y + Y / 2)
        ok(x[1] + G, y + Y / 2, x[2], m)
    for i in (2, 3, 4):
        ok(x[i] + G, m, x[i + 1], m)
    ok(x[5] + G / 2, orta, x[5] + G / 2, satir[3] + Y)
    ax.text(0, -0.45, _("* ince ayarlı multilingual-e5-small"),
            fontsize=7, color=IKINCIL)
    kaydet(fig, "sekil1_yontem_akisi")


def sekil2_ana(O):
    sistemler = [KENDI, "llm_chatgpt", "llm_gemini", "llm_claude"]
    fig, eksenler = plt.subplots(1, 2, figsize=(7.2, 2.2), sharey=True)
    for ax, kosul, baslik in zip(eksenler, ("K1", "K2"), ("K1: yalnız harf sayısı", "K2: + bilinen harfler")):
        g = O[(O.kume == "test_llm") & (O.kosul == kosul)].set_index("sistem")
        for i, s in enumerate(sistemler):
            ad, renk = SISTEM[s]
            r = g.loc[s]
            y = len(sistemler) - 1 - i
            ax.plot([r.ga_alt, r.ga_ust], [y, y], color=renk, lw=2, solid_capstyle="round")
            ax.plot(r.ilk1, y, "o", ms=8, color=renk, mec="white", mew=1.5)
            ax.text(r.ga_ust + 1.5, y, sayi(r.ilk1), va="center", fontsize=8)
        ax.set_yticks(range(len(sistemler)), [_(SISTEM[s][0]) for s in reversed(sistemler)])
        ax.set_ylim(-0.5, len(sistemler) - 0.5)
        ax.set_xlim(25, 108); ax.set_title(_(baslik), fontsize=9, loc="left")
        ax.set_xlabel(_("İlk-1 doğruluk (%), %95 güven aralığı")); ax.grid(axis="y", visible=False)
    kaydet(fig, "sekil2_ana_sonuclar")


def sekil3_tur(M):
    sistemler = [KENDI, "llm_chatgpt", "llm_gemini", "llm_claude"]
    turler = [t for t in TUR_AD]
    g = M[(M.kume == "test_llm") & M.sistem.isin(sistemler) & M.tur.isin(turler)]
    fig, eksenler = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, kosul in zip(eksenler, ("K1", "K2")):
        t = g[g.kosul == kosul].pivot_table(index="tur", columns="sistem", values="d1", aggfunc="mean") * 100
        t = t.reindex(index=turler, columns=sistemler)
        ax.imshow(t.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for (i, j), v in np.ndenumerate(t.values):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if v > 60 else METIN)
        n = g[(g.kosul == kosul) & (g.sistem == KENDI)].groupby("tur").size().reindex(turler)
        ax.set_yticks(range(len(turler)), [f"{_(TUR_AD[k])} (n={n[k]})" for k in turler])
        ax.set_xticks(range(len(sistemler)), [_(SISTEM[s][0]) for s in sistemler], rotation=30, ha="right")
        ax.set_title(f"{_(kosul)}: {_('ilk-1 doğruluk (%)')}", fontsize=9, loc="left"); ax.grid(False)
        ax.spines[:].set_visible(False)
        if kosul == "K2":
            ax.set_yticklabels([])
    kaydet(fig, "sekil3_ipucu_turu")


def sunum_hata(M):
    sistemler = [KENDI, "llm_chatgpt", "llm_gemini", "llm_claude"]
    gruplar = [("Doğru", ["dogru"], "#2370cd"), ("Geçerli alternatif", ["gecerli_alt"], "#9dc8f7"),
               ("Yanlış (+ Türkçe karakter)", ["yanlis", "tr_karakter", "bos"], "#b3b3b3"),
               ("Kısıt ihlali (uzunluk/harf)", ["uzunluk", "maske"], "#f47230")]
    g = M[(M.kume == "test_llm") & M.sistem.isin(sistemler)]
    fig, eksenler = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    for ax, kosul in zip(eksenler, ("K1", "K2")):
        for i, s in enumerate(sistemler):
            h = g[(g.kosul == kosul) & (g.sistem == s)].hata
            sol = 0
            y = len(sistemler) - 1 - i
            for ad, turler, renk in gruplar:
                v = 100 * h.isin(turler).mean()
                ax.barh(y, v, left=sol, color=renk, height=0.6, edgecolor="white", linewidth=1, label=_(ad) if i == 0 else None)
                if v >= 7:
                    ax.text(sol + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if renk in ("#2370cd", "#f47230") else METIN)
                sol += v
        ax.set_yticks(range(len(sistemler)), [_(SISTEM[s][0]) for s in reversed(sistemler)])
        ax.set_xlim(0, 100); ax.set_title(_(kosul), fontsize=9, loc="left"); ax.set_xlabel(_("İlk tahminlerin oranı (%)"))
        ax.grid(axis="y", visible=False)
    eksenler[0].legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.32), fontsize=7.2)
    kaydet(fig, "sunum_hata_turleri")


def gruplu_cubuk(ax, tablo, sistemler, kategoriler, etiketler, n):
    w = 0.8 / len(sistemler)
    for k, s in enumerate(sistemler):
        ad, renk = SISTEM[s]
        x = np.arange(len(kategoriler)) + (k - (len(sistemler) - 1) / 2) * w
        v = tablo.reindex(index=kategoriler)[s].values
        ax.bar(x, v, width=w * 0.92, color=renk, label=_(ad))
    ax.set_xticks(range(len(kategoriler)), [f"{_(etiketler[c])}\n(n={n[c]})" for c in kategoriler], fontsize=7.5)
    ax.set_ylim(0, 100); ax.grid(axis="x", visible=False)


def sekil4_ezber(M):
    sistemler = [KENDI, "llm_chatgpt", "llm_gemini", "llm_claude"]
    kat = list(GORULME_AD)
    g = M[(M.kume == "test_llm") & M.sistem.isin(sistemler)]
    fig, eksenler = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, kosul in zip(eksenler, ("K1", "K2")):
        h = g[g.kosul == kosul]
        t = h.pivot_table(index="gorulme", columns="sistem", values="d1", aggfunc="mean") * 100
        n = h[h.sistem == KENDI].groupby("gorulme").size()
        gruplu_cubuk(ax, t, sistemler, kat, GORULME_AD, n)
        ax.set_title(_(kosul), fontsize=9, loc="left")
    eksenler[0].set_ylabel(_("İlk-1 doğruluk (%)"))
    eksenler[0].legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.25), fontsize=7.5)
    kaydet(fig, "sekil4_ezber_duzeyi")


def main():
    global DIL
    ap = argparse.ArgumentParser()
    ap.add_argument("--dil", choices=["tr", "en", "hepsi"], default="hepsi")
    diller = ["tr", "en"] if ap.parse_args().dil == "hepsi" else [ap.parse_args().dil]
    for DIL in diller:
        ciz()


def ciz():
    O = pd.read_csv(SONUC / "ozet_sonuclar.csv")
    M = pd.read_csv(SONUC / "ham_sonuclar.csv", keep_default_na=False)
    M["d1"] = M.d1.astype(str).eq("True")
    sekil1_akis()
    sekil2_ana(O)
    sekil3_tur(M)
    sunum_hata(M)
    sekil4_ezber(M)


if __name__ == "__main__":
    main()
