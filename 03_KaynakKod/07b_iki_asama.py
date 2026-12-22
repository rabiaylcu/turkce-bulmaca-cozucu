"""Adım 7b: Bildirideki son çözücü (iki aşama).

1. aşama: 07_cozucu.py'deki kanallara iki ters çift kanalı eklenir (ters.py); 16 özellikli sıralayıcı adayları dizer.
2. aşama: ilk 30 aday kontrol modeliyle (06c) puanlanır; 19 özellikli ikinci sıralayıcı son sırayı verir.
İki sıralayıcı da yalnız doğrulama kümesiyle eğitilir. Doğrulama sonuçları ipucu bazında 5 katlı çapraz doğrulamadır.

Ara tablolar (aday özellikleri ve kontrol puanları) veri/ozellikler/ altındadır; varsa oradan okunur.
Baştan hesaplamak için: --bastan (gömme ve kontrol modeli çalışır; 8 GB bellekli M1'de yaklaşık bir saat).

Kullanım: python 07b_iki_asama.py [--test] [--bastan]
Çıktı   : sonuclar/tahminler/{cozucu_ters_hgb,cozucu_iki_asama}__<küme>__K{1,2}.parquet, sonuclar/cozucu_iki_asama_<küme>.csv
"""
import argparse
import importlib

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold

from ortak import (ISLENMIS, KOK, KOSULLAR, SONUC, VERI, AdayHavuzu, basari, kisit_maskesi, kume_oku, referans,
                   tahmin_kaydet)
from ters import (ASAMA1, ASAMA2, ILK_ADAY, AdayMetni, ozellik_ekle, parcalar, siralayici, tanim_temiz,
                  ters_ciftler, yaz)

c7 = importlib.import_module("07_cozucu")
GOMME = "modeller/ters_42"
KONTROL = KOK / "modeller" / "kontrol"
OZELLIK = VERI / "ozellikler"


def aday_tablolari(kume, gomme=GOMME):
    """{kosul: aday-özellik tablosu}: beş kanal + sıklık önseli; her kanaldan kısıta uyan ilk 30 aday."""
    df, ref = kume_oku(kume).reset_index(drop=True), referans(kume)
    soz = pd.read_parquet(ISLENMIS / "sozluk.parquet")
    tan = soz.explode("tanimlar")
    vocab = sorted(set(ref.cevap) | set(soz.cevap))
    cid = {c: i for i, c in enumerate(vocab)}
    ti = ters_ciftler(ref.ipucu, ref.cevap, cid)
    ts = ters_ciftler(tanim_temiz(tan.tanimlar), tan.cevap, cid)
    print(f"ters ipucu çifti {len(ti)}, ters sözlük çifti {len(ts)}", flush=True)
    model = c7.gomme_modeli(str(gomme)).float()

    def kod(metinler, onek):
        return c7.kodla(model, str(gomme), list(metinler), onek)

    def kanal(tablo):
        return c7.Kanal(tablo.cevap.map(cid).to_numpy(), len(vocab))

    Q = kod(df.ipucu, "query: ")
    kanallar = {"gomme": (kanal(ref), kod(ref.ipucu, "query: ")),
                "sozluk": (kanal(tan), kod(tan.tanimlar, "passage: ")),
                "ters_i": (kanal(ti), kod(map(yaz, ti.ipucu), "query: ")),
                "ters_s": (kanal(ts), kod(map(yaz, ts.ipucu), "query: "))}
    tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True, dtype=np.float32)
    X = tf.fit_transform(ref.ipucu_norm)
    QT = tf.transform(df.ipucu_norm)
    tam = {}  # ipucunun bir parçası ters çiftte aynen geçiyorsa: parça → aday → kaynak
    for tablo, kaynak in ((ti, "i"), (ts, "s")):
        for c, i in zip(tablo.cevap, tablo.ipucu):
            tam.setdefault(i, {}).setdefault(cid[c], set()).add(kaynak)
    say, sozlukte = ref.cevap.value_counts(), set(soz.cevap)
    ls = np.log1p(np.array([say.get(c, 0) for c in vocab], dtype=np.float32))
    so = np.array([c in sozlukte for c in vocab], dtype=np.float32)
    havuz, out = AdayHavuzu(vocab), {k: [] for k in KOSULLAR}
    for a in range(0, len(df), 64):
        P = {"tfidf": kanallar["gomme"][0].topla((QT[a:a + 64] @ X.T).toarray())}
        P.update({k: kan.topla(Q[a:a + 64] @ E.T) for k, (kan, E) in kanallar.items()})
        for r, s in enumerate(df.iloc[a:a + 64].itertuples()):
            es = {}
            for w in parcalar(s.ipucu):
                for c, kaynak in tam.get(w, {}).items():
                    es.setdefault(c, set()).update(kaynak)
            for kosul in KOSULLAR:
                idx = havuz.uyan(s.uzunluk, kisit_maskesi(s, kosul))
                if len(idx) == 0:
                    continue
                sec = set()
                for v in [P[k][r, idx] for k in P] + [ls[idx]]:
                    sec.update(idx[np.argsort(-v)[:c7.TOP_KANAL]])
                sec = np.array(sorted(sec))
                out[kosul].append(pd.DataFrame({
                    "kimlik": s.kimlik, "aday": havuz.cevaplar[sec], "etiket": havuz.cevaplar[sec] == s.cevap,
                    **{k: P[k][r, sec] for k in P}, "log_siklik": ls[sec], "sozlukte": so[sec],
                    "tam_i": np.float32(["i" in es.get(c, ()) for c in sec]),
                    "tam_s": np.float32(["s" in es.get(c, ()) for c in sec])}))
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}


def kontrol_puani(kume, A):
    """Kontrol modelinin (ipucu, aday metni) puanları."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    cihaz = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(KONTROL)
    m = AutoModelForSequenceClassification.from_pretrained(KONTROL, dtype=torch.float32).to(cihaz).eval()
    ipucu, metin = kume_oku(kume).set_index("kimlik").ipucu, AdayMetni(referans(kume))
    q, t = ipucu.loc[A.kimlik].tolist(), [metin(c) for c in A.aday]
    sira, puan = np.argsort([len(a) + len(b) for a, b in zip(q, t)]), np.zeros(len(A), np.float32)
    with torch.inference_mode():
        for a in range(0, len(q), 64):
            i = sira[a:a + 64]
            x = tok([q[k] for k in i], [t[k] for k in i], padding=True, truncation=True, max_length=128, return_tensors="pt")
            puan[i] = m(**x.to(cihaz)).logits.view(-1).float().cpu().numpy()
    return puan


def tablo_oku(ad, uret, bastan):
    yol = OZELLIK / f"{ad}.parquet"
    if bastan or not yol.exists():
        OZELLIK.mkdir(parents=True, exist_ok=True)
        uret().to_parquet(yol, index=False)
    return pd.read_parquet(yol)


def capraz(A, ozellikler):
    p = np.zeros(len(A))
    for tr, te in GroupKFold(5).split(A, groups=A.kimlik):
        p[te] = siralayici().fit(A.iloc[tr][ozellikler], A.iloc[tr].etiket).decision_function(A.iloc[te][ozellikler])
    return p


def ikinci_asama_tablosu(kume, kosul, A, p1, bastan):
    """İlk aşamanın ilk 30 adayı + ilk aşama puanı (p1) + kontrol modeli puanı (ce)."""
    def uret():
        B = A.assign(p1=p1)
        B = B[B.groupby("kimlik").p1.rank(ascending=False, method="first") <= ILK_ADAY]
        return B[["kimlik", "aday", "p1"]].assign(ce=kontrol_puani(kume, B))
    C = tablo_oku(f"asama2_{kume}_{kosul}", uret, bastan)
    B = A.merge(C, on=["kimlik", "aday"])
    assert len(B) == len(C), "ara tablolar birbirini tutmuyor; --bastan ile yeniden hesaplayın"
    B["ce_fark"] = B.ce - B.groupby("kimlik").ce.transform("max")
    return B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--bastan", action="store_true")
    a = ap.parse_args()
    kume, ozet = "test" if a.test else "dogrulama", []
    ham = {}
    for k in dict.fromkeys(["dogrulama", kume]):
        if a.bastan or not all((OZELLIK / f"aday_{k}_{x}.parquet").exists() for x in KOSULLAR):
            ham.update({f"aday_{k}_{x}": t for x, t in aday_tablolari(k).items()})
    df = kume_oku(kume)
    for kosul in KOSULLAR:
        V = ozellik_ekle(tablo_oku(f"aday_dogrulama_{kosul}", lambda: ham[f"aday_dogrulama_{kosul}"], a.bastan))
        V2 = ikinci_asama_tablosu("dogrulama", kosul, V, capraz(V, ASAMA1), a.bastan)
        if a.test:
            A = ozellik_ekle(tablo_oku(f"aday_test_{kosul}", lambda: ham[f"aday_test_{kosul}"], a.bastan))
            p1 = siralayici().fit(V[ASAMA1], V.etiket).decision_function(A[ASAMA1])
            A2 = ikinci_asama_tablosu("test", kosul, A, p1, a.bastan)
            p2 = siralayici().fit(V2[ASAMA2], V2.etiket).decision_function(A2[ASAMA2])
        else:
            A, p1, A2, p2 = V, capraz(V, ASAMA1), V2, capraz(V2, ASAMA2)
        for ad, tablo, puan in (("cozucu_ters_hgb", A, p1), ("cozucu_iki_asama", A2, p2)):
            tahmin = c7.sirala(tablo, puan)
            tahmin_kaydet(ad, kume, kosul, tahmin)
            b = basari(df, tahmin, k=(1, 3, 5))
            b.update({f"ilk1_{g}": basari(df[df.gorulme == g], tahmin)["ilk1"]
                      for g in ("ayni_ipucu", "cevap_goruldu", "gorulmemis")})
            ozet.append({"kume": kume, "kosul": kosul, "sistem": ad, **b})
    t = pd.DataFrame(ozet)
    t.to_csv(SONUC / f"cozucu_iki_asama_{kume}.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
