"""Adım 7: Kendi çözücü — getirme + harf kısıtı + yeniden sıralama.

Aday sözcük dağarcığı: referans kümedeki cevaplar ∪ Vikisözlük maddeleri.
Kanallar (her aday cevap için bir puan; puan = o cevaba bağlı öğelerle en yüksek benzerlik):
  tfidf   : ipucu ↔ önceki ipuçları, harf 2–4-gram TF-IDF kosinüs
  gomme   : ipucu ↔ önceki ipuçları, cümle gömme kosinüs ("query: " öneki)
  sozluk  : ipucu ↔ Vikisözlük tanımları, cümle gömme kosinüs ("query: " / "passage: ")
  siklik  : log(1 + cevabın referansta geçme sayısı), sözlükte var mı
Kısıt (K1 harf sayısı, K2 maske) puanlamadan önce uygulanır: yalnızca uyan adaylar sıralanır.
Yeniden sıralama: kanallar üzerinde lojistik regresyon. Doğrulama sonucu ipucu bazında 5 katlı çapraz
doğrulamayla raporlanır; test için doğrulama kümesinin tamamıyla eğitilir.

Kullanım: python 07_cozucu.py [--model YOL_VEYA_HF_ADI] [--etiket ad] [--test]
"""
import argparse
import hashlib
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from ortak import (ISLENMIS, KOK, KOSULLAR, SONUC, AdayHavuzu, basari, kisit_maskesi, kume_oku,
                   referans, tahmin_kaydet)

ONBELLEK = KOK / "onbellek"  # gömme önbelleği; depoda yok, ilk çalıştırmada oluşur
HAZIR_MODEL = "intfloat/multilingual-e5-small"
HAZIR_REVIZYON = "614241f622f5"
TOP_KANAL = 30  # yeniden sıralama için her kanaldan alınan aday sayısı
OZELLIKLER_TEMEL = ["tfidf", "gomme", "sozluk", "log_siklik", "sozlukte"]
# Zenginleştirilmiş: görülmemiş cevap bayrağı ve etkileşimi, ipucu içindeki en iyi adaya göre göreli puanlar
OZELLIKLER = OZELLIKLER_TEMEL + ["yeni", "sozluk_x_yeni", "tfidf_fark", "gomme_fark", "sozluk_fark"]


# ---------------------------------------------------------------- gömme

def gomme_modeli(ad):
    import torch
    from sentence_transformers import SentenceTransformer
    cihaz = "mps" if torch.backends.mps.is_available() else "cpu"
    if ad == HAZIR_MODEL:
        return SentenceTransformer(ad, revision=HAZIR_REVIZYON, device=cihaz)
    return SentenceTransformer(ad, device=cihaz)


def kodla(model, model_adi, metinler, onek):
    """Önbellekli kodlama (float16, normalize)."""
    anahtar = hashlib.sha1((model_adi + onek + "\n".join(metinler)).encode()).hexdigest()[:16]
    yol = ONBELLEK / f"{anahtar}.npy"
    if yol.exists():
        return np.load(yol).astype(np.float32)
    ONBELLEK.mkdir(parents=True, exist_ok=True)
    e = model.encode([onek + m for m in metinler], batch_size=128, normalize_embeddings=True,
                     show_progress_bar=len(metinler) > 5000, convert_to_numpy=True)
    e = e.astype(np.float16)
    np.save(yol, e)
    # Önbellekten okununca da float16 kullanıldığı için ilk hesaplamada da aynı yuvarlanmış değer döndürülür;
    # böylece sonuç önbelleğin dolu olup olmamasına bağlı olmaz.
    return e.astype(np.float32)


# ---------------------------------------------------------------- kanal: öğe → cevap, en yüksek benzerlik

class Kanal:
    def __init__(self, ogeler_cevap_id, V):
        sira = np.argsort(ogeler_cevap_id, kind="stable")
        self.sira = sira
        cid = ogeler_cevap_id[sira]
        self.baslar = np.r_[0, np.flatnonzero(np.diff(cid)) + 1]
        self.cevap_idleri = cid[self.baslar]
        self.V = V

    def topla(self, S):
        """S: (b × öğe) benzerlik → (b × V) cevap puanı (öğesi olmayan cevap: 0)."""
        S = S[:, self.sira]
        enb = np.maximum.reduceat(S, self.baslar, axis=1)
        out = np.zeros((S.shape[0], self.V), dtype=np.float32)
        out[:, self.cevap_idleri] = np.maximum(enb, 0)
        return out


def kanal_puanlari(df, ref, sozluk, model, model_adi, V, cid, parca=256):
    """Kanal puanlarını 256'lık parçalar hâlinde üretir: (a, b, {kanal: (b-a) × V}). Bellek ~1 GB."""
    t0 = time.time()
    ref_cid = ref.cevap.map(cid).to_numpy()
    tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True, dtype=np.float32)
    X_tf = tf.fit_transform(ref.ipucu_norm)
    Q_tf = tf.transform(df.ipucu_norm)
    k_ref = Kanal(ref_cid, V)
    print(f"  TF-IDF hazır ({time.time() - t0:.0f} sn)", flush=True)

    X_g = kodla(model, model_adi, ref.ipucu.tolist(), "query: ")
    Q_g = kodla(model, model_adi, df.ipucu.tolist(), "query: ")

    tanim_cevap = sozluk.explode("tanimlar")
    X_s = kodla(model, model_adi, tanim_cevap.tanimlar.tolist(), "passage: ")
    k_s = Kanal(tanim_cevap.cevap.map(cid).to_numpy(), V)
    print(f"  gömmeler hazır ({time.time() - t0:.0f} sn)", flush=True)

    for a in range(0, len(df), parca):
        b = min(a + parca, len(df))
        print(f"  parça {a}-{b} ({time.time() - t0:.0f} sn)", flush=True)
        yield a, b, {"tfidf": k_ref.topla((Q_tf[a:b] @ X_tf.T).toarray()),
                     "gomme": k_ref.topla(Q_g[a:b] @ X_g.T),
                     "sozluk": k_s.topla(Q_g[a:b] @ X_s.T)}


# ---------------------------------------------------------------- aday ve özellik

def aday_ozellikleri(df, P, onsel, havuz, kosul):
    """Her ipucu için kısıta uyan adaylardan her kanalın ilk TOP_KANAL'ı ∪ öncelin ilk TOP_KANAL'ı.
    df ve P aynı parçaya aittir (P[k][r] = df'nin r. satırı)."""
    satirlar = []
    for r, s in enumerate(df.itertuples()):
        idx = havuz.uyan(s.uzunluk, kisit_maskesi(s, kosul))
        if len(idx) == 0:
            continue
        sec = set()
        for v in [P["tfidf"][r, idx], P["gomme"][r, idx], P["sozluk"][r, idx], onsel["log_siklik"][idx]]:
            sec.update(idx[np.argsort(-v.astype(np.float32))[:TOP_KANAL]])
        sec = np.fromiter(sec, dtype=int)
        satirlar.append(pd.DataFrame({
            "kimlik": s.kimlik, "aday": havuz.cevaplar[sec], "etiket": havuz.cevaplar[sec] == s.cevap,
            "tfidf": P["tfidf"][r, sec].astype(np.float32), "gomme": P["gomme"][r, sec].astype(np.float32),
            "sozluk": P["sozluk"][r, sec].astype(np.float32),
            "log_siklik": onsel["log_siklik"][sec], "sozlukte": onsel["sozlukte"][sec]}))
    return satirlar


def ozellik_ekle(A):
    A["yeni"] = (A.log_siklik == 0).astype(np.float32)
    A["sozluk_x_yeni"] = A.sozluk * A.yeni
    for k in ["tfidf", "gomme", "sozluk"]:
        A[f"{k}_fark"] = A[k] - A.groupby("kimlik")[k].transform("max")
    return A


def sirala(A, puan, n=20):
    A = A.assign(puan=puan).sort_values(["kimlik", "puan"], ascending=[True, False])
    return {k: g.aday.tolist()[:n] for k, g in A.groupby("kimlik", sort=False)}


def yeniden_siralayici(tur="lr"):
    if tur == "hgb":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                              min_samples_leaf=50, random_state=0)
    return LogisticRegression(C=1.0, max_iter=2000)


def _puan(m, X):
    return m.decision_function(X)


def sistemler(A, A_egit=None):
    """Ablasyon sistemleri. A_egit verilirse sıralayıcı onunla eğitilir, yoksa A üzerinde 5 katlı CV."""
    out = {
        "tfidf": sirala(A, A.tfidf + 1e-3 * A.log_siklik),
        "gomme": sirala(A, A.gomme + 1e-3 * A.log_siklik),
        "sozluk": sirala(A, A.sozluk + 1e-3 * A.log_siklik),
    }
    for ad, oz, tur in [("gomme+sozluk", ["gomme", "sozluk", "log_siklik", "sozlukte"], "lr"),
                        ("tum_temel", OZELLIKLER_TEMEL, "lr"),
                        ("tum", OZELLIKLER, "lr"),
                        ("tum_hgb", OZELLIKLER, "hgb")]:
        if A_egit is not None:
            m = yeniden_siralayici(tur).fit(A_egit[oz], A_egit.etiket)
            puan = _puan(m, A[oz])
        else:
            puan = np.zeros(len(A))
            for tr, te in GroupKFold(5).split(A, groups=A.kimlik):
                m = yeniden_siralayici(tur).fit(A.iloc[tr][oz], A.iloc[tr].etiket)
                puan[te] = _puan(m, A.iloc[te][oz])
        out[ad] = sirala(A, puan)
    return out


def adaylar_uret(kume, model, model_adi):
    """{kosul: aday-özellik tablosu}"""
    df, ref = kume_oku(kume), referans(kume)
    sozluk = pd.read_parquet(ISLENMIS / "sozluk.parquet")
    vocab = sorted(set(ref.cevap) | set(sozluk.cevap))
    cid = {c: i for i, c in enumerate(vocab)}
    say = ref.cevap.value_counts()
    sozluk_kume = set(sozluk.cevap)
    onsel = {"log_siklik": np.log1p(np.array([say.get(c, 0) for c in vocab], dtype=np.float32)),
             "sozlukte": np.array([c in sozluk_kume for c in vocab], dtype=np.float32)}
    havuz = AdayHavuzu(vocab)
    parcalar = {k: [] for k in KOSULLAR}
    for a, b, P in kanal_puanlari(df, ref, sozluk, model, model_adi, len(vocab), cid):
        for kosul in KOSULLAR:
            parcalar[kosul] += aday_ozellikleri(df.iloc[a:b], P, onsel, havuz, kosul)
    return df, {k: ozellik_ekle(pd.concat(v, ignore_index=True)) for k, v in parcalar.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=HAZIR_MODEL)
    ap.add_argument("--etiket", default="hazir")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    model = gomme_modeli(a.model)
    kume = "test" if a.test else "dogrulama"
    df, AK = adaylar_uret(kume, model, a.model)
    AK_egit = adaylar_uret("dogrulama", model, a.model)[1] if a.test else None
    ozet = []
    for kosul in KOSULLAR:
        A = AK[kosul]
        A_egit = AK_egit[kosul] if a.test else None
        kapsam = A[A.etiket].kimlik.nunique() / len(df)
        for sistem, adaylar in sistemler(A, A_egit).items():
            ad = f"cozucu_{a.etiket}_{sistem}"
            tahmin_kaydet(ad, kume, kosul, adaylar)
            b = basari(df, adaylar)
            b.update({f"ilk1_{g}": basari(df[df.gorulme == g], adaylar)["ilk1"]
                      for g in ["ayni_ipucu", "cevap_goruldu", "gorulmemis"]})
            b["aday_kapsami"] = round(100 * kapsam, 2)
            ozet.append({"kume": kume, "kosul": kosul, "sistem": ad, **b})
            print(ozet[-1])
    t = pd.DataFrame(ozet)
    yol = SONUC / f"cozucu_{a.etiket}_{kume}.csv"
    t.to_csv(yol, index=False)
    print(t.to_markdown(index=False))


if __name__ == "__main__":
    main()
