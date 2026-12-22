"""Adım 6c: Kontrol modeli (çapraz kodlayıcı). İpucuyla aday metnini birlikte okuyup adaya puan verir.

Temel: dbmdz/bert-base-turkish-cased. Eğitim: eğitim kümesinden 40.000 ipucu; her biri için doğru cevap ve aynı
uzunlukta 7 zor yanlış aday (06b modelinin en yakın bulduğu ipuçları ve tanımlardan). Soru ipucunun kendisi aday
metninden çıkarılır; soruların %30'unda eski ipuçları hiç gösterilmez (görülmemiş cevap durumu). Kayıp: 8 aday
üzerinde softmax. 2 epok, toplu 8 soru, öğrenme oranı 2e-5. Google Colab'da (T4) yaklaşık 57 dakika sürdü.
Kullanım: python 06c_egit_kontrol.py [--gomme modeller/ters_42]
"""
import argparse
import random

import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from ortak import ISLENMIS, KOK, TOHUM, ipucu_normal, kume_oku
from ters import AdayMetni

BERT = "dbmdz/bert-base-turkish-cased"
SORU, YANLIS, EPOK, TOPLU = 40_000, 7, 2, 8


def sorular(gomme, cihaz, rng):
    e, soz = kume_oku("egitim"), pd.read_parquet(ISLENMIS / "sozluk.parquet")
    metin, uz = AdayMetni(e), {}
    for c in sorted(set(e.cevap) | set(soz.cevap)):
        uz.setdefault(len(c), []).append(c)
    m = SentenceTransformer(gomme, device=cihaz)

    def kod(x, onek):
        return torch.tensor(m.encode([onek + y for y in x], batch_size=256, normalize_embeddings=True)).to(cihaz)
    q, tan = e.sample(SORU, random_state=TOHUM), soz.explode("tanimlar")
    E, D, Q = kod(e.ipucu.tolist(), "query: "), kod(tan.tanimlar.tolist(), "passage: "), kod(q.ipucu.tolist(), "query: ")
    ec, dc, out = e.cevap.to_numpy(), tan.cevap.to_numpy(), []
    for a in range(0, len(q), 256):
        i1 = (Q[a:a + 256] @ E.T).topk(200).indices.cpu().numpy()
        i2 = (Q[a:a + 256] @ D.T).topk(200).indices.cpu().numpy()
        for r, s in enumerate(q.iloc[a:a + 256].itertuples()):
            z = list(dict.fromkeys(c for j in range(200) for c in (ec[i1[r, j]], dc[i2[r, j]])
                                   if len(c) == len(s.cevap) and c != s.cevap))[:15]
            rng.shuffle(z)
            z = z[:YANLIS]
            while len(z) < YANLIS:
                z.append(rng.choice(uz[len(s.cevap)]))
            ipuclu, haric = rng.random() > 0.3, ipucu_normal(s.ipucu)
            out.append((s.ipucu, [metin(c, haric, ipuclu) for c in [s.cevap] + z]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gomme", default=str(KOK / "modeller" / "ters_42"))
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    rng = random.Random(TOHUM)
    torch.manual_seed(TOHUM)
    s = sorular(ap.parse_args().gomme, cihaz, rng)
    tok = AutoTokenizer.from_pretrained(BERT)
    m = AutoModelForSequenceClassification.from_pretrained(BERT, num_labels=1).to(cihaz).train()
    adim = EPOK * (len(s) // TOPLU)
    op = torch.optim.AdamW(m.parameters(), lr=2e-5, weight_decay=0.01)
    plan = get_linear_schedule_with_warmup(op, adim // 10, adim)
    olcek, n = torch.amp.GradScaler("cuda", enabled=cihaz == "cuda"), 0
    for _ in range(EPOK):
        rng.shuffle(s)
        for a in range(0, len(s) - TOPLU + 1, TOPLU):
            g = s[a:a + TOPLU]
            x = tok([q for q, z in g for _ in z], [y for _, z in g for y in z], padding=True, truncation=True,
                    max_length=128, return_tensors="pt").to(cihaz)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cihaz == "cuda"):
                o = m(**x).logits.view(len(g), -1)
            kayip = torch.nn.functional.cross_entropy(o.float(), torch.zeros(len(g), dtype=torch.long, device=cihaz))
            op.zero_grad()
            olcek.scale(kayip).backward()
            olcek.unscale_(op)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            olcek.step(op)
            olcek.update()
            plan.step()
            n += 1
            if n % 500 == 0:
                print(f"adım {n}/{adim} kayıp {kayip.item():.3f}", flush=True)
    yol = KOK / "modeller" / "kontrol"
    m.eval().half().save_pretrained(yol)
    tok.save_pretrained(yol)
    print("kaydedildi:", yol)


if __name__ == "__main__":
    main()
