"""
Adım 1 — Veri bölme. BİR KEZ çalıştırılır, çıktısı (splits.npz) tüm koşularda kullanılır.

Ne yapar:
  1. CIFAR-10'u indirir (50k train + 10k test).
  2. 50k train'den her sınıftan 500 görüntüyü validation'a ayırır  -> 45k train / 5k val.
  3. 45k train'den sınıf dengeli, İÇ İÇE %10 / %25 / %50 alt kümeleri seçer
     (%10 ⊂ %25 ⊂ %50 ⊂ %100). Böylece oranlar arasındaki tek fark veri MİKTARI olur.
  4. Normalization için kanal ortalaması / std'sini SADECE 45k train'den hesaplar
     (val/test istatistiği kullanmak test bilgisini eğitime sızdırır).

Çalıştırma:  python scripts/make_splits.py
"""
import sys
from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT = ROOT / "splits.npz"

SEED = 0               # sabit seed -> herkes aynı bölmeyi üretir
NUM_CLASSES = 10
VAL_PER_CLASS = 500    # 10 sınıf x 500 = 5000 validation
FRACTIONS = {"sub10": 0.10, "sub25": 0.25, "sub50": 0.50}


def main():
    if OUT.exists() and "--force" not in sys.argv:
        print(f"{OUT.name} zaten var. Yeniden üretmek için --force ekle.")
        return

    train_set = CIFAR10(DATA_DIR, train=True, download=True)
    CIFAR10(DATA_DIR, train=False, download=True)  # test setini de indir
    labels = np.array(train_set.targets)

    rng = np.random.default_rng(SEED)
    train_idx, val_idx = [], []
    subsets = {k: [] for k in FRACTIONS}

    for c in range(NUM_CLASSES):
        # Bu sınıfın tüm indexlerini karıştır
        idx_c = rng.permutation(np.where(labels == c)[0])
        val_idx.append(idx_c[:VAL_PER_CLASS])
        rest = idx_c[VAL_PER_CLASS:]                 # 4500 görüntü
        train_idx.append(rest)
        # İç içe alt kümeler: karışık sıranın ilk %p'si
        for name, p in FRACTIONS.items():
            subsets[name].append(rest[: int(round(len(rest) * p))])

    train_idx = np.sort(np.concatenate(train_idx))
    val_idx = np.sort(np.concatenate(val_idx))
    subsets = {k: np.sort(np.concatenate(v)) for k, v in subsets.items()}

    # Normalization istatistikleri: sadece 45k train, piksel değerleri [0,1]
    x = train_set.data[train_idx].astype(np.float64) / 255.0   # (N, 32, 32, 3)
    mean = x.mean(axis=(0, 1, 2))
    std = x.std(axis=(0, 1, 2))

    np.savez(OUT, train=train_idx, val=val_idx, mean=mean, std=std, seed=SEED, **subsets)

    # ---- Kontroller ----
    assert len(np.intersect1d(train_idx, val_idx)) == 0, "train ve val çakışıyor!"
    assert set(subsets["sub10"]) <= set(subsets["sub25"]) <= set(subsets["sub50"]) <= set(train_idx)

    print(f"Kaydedildi: {OUT}")
    for name, idx in [("train (%100)", train_idx), ("sub50", subsets["sub50"]),
                      ("sub25", subsets["sub25"]), ("sub10", subsets["sub10"]), ("val", val_idx)]:
        counts = np.bincount(labels[idx], minlength=NUM_CLASSES)
        print(f"  {name:13s} {len(idx):6d} görüntü | sınıf başına: {counts.min()}–{counts.max()}")
    print(f"  test          {10000:6d} görüntü (dokunulmuyor)")
    print(f"  mean = {np.round(mean, 4)}  std = {np.round(std, 4)}")


if __name__ == "__main__":
    main()
