"""Eğitim kodunun testi (kısa koşular, ayrı bir klasöre): python scripts/check_train.py

1. ResNet %10 veri, 3 epoch — ama 1 epoch sonra 'kesiliyor', sonra kaldığı yerden devam ediyor
   -> kesintisiz koşuyla AYNI sonucu vermeli (resume doğru çalışıyor mu?)
2. Distillation: ViT, az önceki ResNet'i öğretmen olarak kullanıyor
3. Strong augmentation (RandAugment + Mixup/CutMix) çalışıyor mu
"""
import csv
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.train import run

OUT = ROOT / "runs_debug"


def last_row(name):
    return list(csv.DictReader(open(OUT / name / "log.csv")))[-1]


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    base = dict(model="resnet", fraction=0.10, seed=0, epochs=3, warmup_epochs=1)

    print("=== 1a) Kesintisiz 3 epoch ===")
    run({**base, "name": "rn_nonstop"}, out_root=OUT)
    print("\n=== 1b) 1 epoch sonra kesinti, sonra devam ===")
    run({**base, "name": "rn_resumed"}, out_root=OUT, stop_after=1)
    run({**base, "name": "rn_resumed"}, out_root=OUT)
    a, b = last_row("rn_nonstop"), last_row("rn_resumed")
    print(f"\nkesintisiz: val acc {a['val_acc']}  |  kesintili+devam: val acc {b['val_acc']}")
    diff = abs(float(a["val_acc"]) - float(b["val_acc"]))
    # cudnn.benchmark küçük sayısal farklar yaratabilir; 0.01'den küçük fark kabul
    assert diff < 0.01, f"resume farklı sonuç verdi: {diff}"
    print(f"[OK] Resume doğru (fark {diff:.4f})")

    print("\n=== 2) Distillation (öğretmen: rn_nonstop) ===")
    run(dict(name="distill_test", model="vit", fraction=0.10, seed=0, epochs=2, warmup_epochs=1,
             teacher="rn_nonstop"), out_root=OUT)
    print("[OK] Distillation çalışıyor")

    print("\n=== 3) Strong augmentation ===")
    for m in ("vit", "resnet"):
        run(dict(name=f"{m}_strong_test", model=m, fraction=0.10, aug="strong", seed=0, epochs=2,
                 warmup_epochs=1), out_root=OUT)
    print("[OK] Strong augmentation çalışıyor")

    files = sorted(p.name for p in (OUT / "rn_nonstop").iterdir())
    print(f"\nBir koşunun klasörü: {files}")


if __name__ == "__main__":
    main()
