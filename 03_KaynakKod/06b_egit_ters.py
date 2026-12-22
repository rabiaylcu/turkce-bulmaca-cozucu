"""Adım 6b: Gömme modelinin ters çiftlerle ince ayarı (yalnız eğitim kümesi ve sözlük).

06_egit.py'deki çiftlere eklenenler: ipucu ↔ cevap kelimesi ve ters çift ↔ cevap kelimesi.
--terssiz: aynı eğitim ters çiftler olmadan (karşılaştırma için). Google Colab'da (T4) 42, 1 ve 2 tohumlarıyla çalıştırıldı.
Kullanım: python 06b_egit_ters.py --ad ters_42 [--tohum 42] [--terssiz]
"""
import argparse
import importlib
import random

import pandas as pd
import torch
from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments, losses)

from ortak import ISLENMIS, KOK, TOHUM, kume_oku
from ters import tanim_temiz, ters_ciftler, yaz

adim6 = importlib.import_module("06_egit")


def ciftler(rng, terssiz=False):
    e = kume_oku("egitim")
    soz = pd.read_parquet(ISLENMIS / "sozluk.parquet")
    tan, tanimlar = soz.explode("tanimlar"), soz.set_index("cevap").tanimlar
    havuz = set(e.cevap) | set(soz.cevap)
    ters = pd.concat([ters_ciftler(e.ipucu, e.cevap, havuz),
                      ters_ciftler(tanim_temiz(tan.tanimlar), tan.cevap, havuz)]).drop_duplicates()
    ters = ters.groupby("cevap").ipucu.apply(lambda x: [yaz(w) for w in x]).to_dict()
    duz = e.groupby("cevap").ipucu.apply(lambda x: x.drop_duplicates().tolist()).to_dict()
    if terssiz:
        ters = {}
    c, say = [], {"ipucu-ipucu": 0, "ipucu-tanım": 0, "ipucu-kelime": 0, "ters-kelime": 0}

    def ekle(cevap, a, b, tur):
        c.append((cevap, a, b))
        say[tur] += 1

    for cv in sorted(set(duz) | set(ters)):
        ip, t = list(duz.get(cv, [])), list(ters.get(cv, []))
        rng.shuffle(ip)
        rng.shuffle(t)
        for a, b in list(zip(ip[0::2], ip[1::2]))[:3]:
            ekle(cv, "query: " + a, "query: " + b, "ipucu-ipucu")
        if cv in tanimlar.index:
            for a in ip[:2]:
                ekle(cv, "query: " + a, "passage: " + rng.choice(list(tanimlar[cv])), "ipucu-tanım")
        for a in ([] if terssiz else ip[:1]):
            ekle(cv, "query: " + a, "passage: " + yaz(cv), "ipucu-kelime")
        for a in t[:1]:
            ekle(cv, "query: " + a, "passage: " + yaz(cv), "ters-kelime")
    return c, say


def sirala(c, rng):
    """Aynı cevap aynı toplu içinde tekrar etmesin diye çiftleri cevaplara göre dağıtır."""
    kova = {}
    for x in c:
        kova.setdefault(x[0], []).append(x)
    kalan, out = list(kova.values()), []
    for k in kalan:
        rng.shuffle(k)
    while kalan:
        rng.shuffle(kalan)
        out.extend(k.pop() for k in kalan)
        kalan = [k for k in kalan if k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ad", required=True)
    ap.add_argument("--tohum", type=int, default=TOHUM)
    ap.add_argument("--terssiz", action="store_true")
    a = ap.parse_args()
    rng = random.Random(a.tohum)
    torch.manual_seed(a.tohum)
    c, say = ciftler(rng, a.terssiz)
    c = sirala(c, rng)
    print(len(c), say, flush=True)
    m = SentenceTransformer(adim6.MODEL, revision=adim6.REVIZYON)
    m.max_seq_length = 48
    for p in m[0].auto_model.embeddings.word_embeddings.parameters():
        p.requires_grad = False
    veri = Dataset.from_dict({"anchor": [x[1] for x in c], "positive": [x[2] for x in c]})
    yol = KOK / "modeller" / a.ad
    args = SentenceTransformerTrainingArguments(
        output_dir=str(yol / "_ara"), num_train_epochs=1, per_device_train_batch_size=adim6.TOPLU, learning_rate=2e-5,
        warmup_ratio=0.1, seed=a.tohum, logging_steps=100, save_strategy="no", report_to="none",
        fp16=torch.cuda.is_available(), dataloader_drop_last=True, disable_tqdm=True)
    t = SentenceTransformerTrainer(model=m, args=args, train_dataset=veri, loss=losses.MultipleNegativesRankingLoss(m))
    t._get_train_sampler = lambda *x, **k: torch.utils.data.SequentialSampler(veri)
    t.train()
    m.save(str(yol))
    print("kaydedildi:", yol)


if __name__ == "__main__":
    main()
