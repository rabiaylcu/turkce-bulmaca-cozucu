"""Adım 6: Gömme modelinin bulmaca ipuçlarına ince ayarı (kontrastif öğrenme).

Eğitim çiftleri (yalnızca eğitim kümesinden; doğrulama/test hiç kullanılmaz):
  ipucu ↔ aynı cevabın başka bir ipucu   ("query: " / "query: ")
  ipucu ↔ cevabın Vikisözlük tanımı      ("query: " / "passage: ")
Kayıp: MultipleNegativesRankingLoss (toplu içi negatifler). Aynı cevaba ait iki çift aynı toplu içinde
yanlış negatif olmasın diye çiftler cevaplara göre sırayla dağıtılır (1.081 topludan yalnız birinde bir tekrar kalır).

Çıktı: modeller/e5s_ince_e{epok}/  (depoda yer almaz, yeniden üretilebilir)
Kullanım: python 06_egit.py [--epok 1] [--en_cok_cift 150000]
"""
import argparse
import random

import pandas as pd
import torch
from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments, losses)

from ortak import ISLENMIS, KOK, TOHUM, kume_oku

MODEL = "intfloat/multilingual-e5-small"
REVIZYON = "614241f622f5"
TOPLU = 64


def ciftler(en_cok, rng):
    egitim = kume_oku("egitim")
    sozluk = pd.read_parquet(ISLENMIS / "sozluk.parquet").set_index("cevap").tanimlar
    c = []
    for cevap, g in egitim.groupby("cevap"):
        ipuclari = g.ipucu.drop_duplicates().tolist()
        rng.shuffle(ipuclari)
        # ipucu ↔ ipucu: ardışık eşleme, cevap başına en çok 3 çift
        for a, b in list(zip(ipuclari[0::2], ipuclari[1::2]))[:3]:
            c.append((cevap, "query: " + a, "query: " + b))
        # ipucu ↔ tanım: cevap başına en çok 2 çift
        if cevap in sozluk.index:
            tanimlar = list(sozluk[cevap])
            for ip in ipuclari[:2]:
                c.append((cevap, "query: " + ip, "passage: " + rng.choice(tanimlar)))
    rng.shuffle(c)
    c = c[:en_cok]
    # toplu içinde aynı cevap tekrar etmesin: cevaplara göre sırala-dağıt
    kovalar = {}
    for x in c:
        kovalar.setdefault(x[0], []).append(x)
    sira, kalan = [], list(kovalar.values())
    while kalan:
        rng.shuffle(kalan)
        sira.extend(k.pop() for k in kalan)
        kalan = [k for k in kalan if k]
    return sira


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epok", type=int, default=1)
    ap.add_argument("--en_cok_cift", type=int, default=150_000)
    ap.add_argument("--en_cok_adim", type=int, default=-1)  # hız ölçümü için
    a = ap.parse_args()
    rng = random.Random(TOHUM)
    torch.manual_seed(TOHUM)
    c = ciftler(a.en_cok_cift, rng)
    print(f"{len(c)} eğitim çifti; ipucu↔ipucu {sum(x[2].startswith('query') for x in c)}, "
          f"ipucu↔tanım {sum(x[2].startswith('passage') for x in c)}")
    veri = Dataset.from_dict({"anchor": [x[1] for x in c], "positive": [x[2] for x in c]})

    model = SentenceTransformer(MODEL, revision=REVIZYON)
    model.max_seq_length = 48
    # 250 bin satırlık çok dilli sözcük tablosunu dondur: Adam durumlarıyla ~1,5 GB tutuyordu (8 GB Mac'te
    # MPS bellek hatası). Yalnızca transformer katmanları eğitilir.
    for p in model[0].auto_model.embeddings.word_embeddings.parameters():
        p.requires_grad = False
    cikti = KOK / "modeller" / f"e5s_ince_e{a.epok}"
    args = SentenceTransformerTrainingArguments(
        output_dir=str(cikti / "_ara"), num_train_epochs=a.epok, per_device_train_batch_size=TOPLU,
        learning_rate=2e-5, warmup_ratio=0.1, seed=TOHUM, logging_steps=200, save_strategy="no",
        report_to="none", dataloader_drop_last=True, max_steps=a.en_cok_adim)
    # veri sırası korunmalı (toplu içi tekrar önleme): karıştırmayı kapat
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=veri,
                                         loss=losses.MultipleNegativesRankingLoss(model))
    trainer._get_train_sampler = lambda *x, **k: torch.utils.data.SequentialSampler(veri)
    trainer.train()
    model.save(str(cikti))
    print("kaydedildi:", cikti)


if __name__ == "__main__":
    main()
