"""
E1 — TEST SETİNDE FİNAL DEĞERLENDİRME. Bütün koşular bittikten sonra BİR KEZ çalıştırılır.

    python scripts/evaluate_test.py

runs/ (Grup A, RTX 3060) ve runs_colab/ (Grup B + 2 referans, Colab T4) altındaki bitmiş her koşunun
final.pt modelini 10k test görüntüsünde değerlendirir. İki klasörde aynı isimli koşu olduğu için
anahtar "<klasör>/<koşu>" (ör. runs_colab/vit_full_s0):
    results/test_results.csv               koşu başına test accuracy / loss
    results/preds/<klasör>/<koşu>.npz      her test görüntüsü için olasılıklar (confusion matrix + failure case'ler için)
Daha önce değerlendirilmiş koşuları atlar (test setine tekrar tekrar bakmamak için).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import get_loaders
from src.models import load_trained

RES = ROOT / "results"


RUN_DIRS = [ROOT / "runs", ROOT / "runs_colab"]


def main(run_dirs=RUN_DIRS):
    out_csv = RES / "test_results.csv"
    RES.mkdir(exist_ok=True)
    done = set()
    if out_csv.exists():
        done = {r["name"] for r in csv.DictReader(open(out_csv))}
    else:
        with open(out_csv, "w", newline="") as f:
            csv.writer(f).writerow(["name", "test_acc", "test_loss"])

    _, _, test_dl = get_loaders(fraction=0.10, aug="none")   # fraction önemsiz: sadece test loader'ı kullanılıyor
    finished = [p.parent for d in run_dirs for p in sorted(Path(d).glob("*/final.pt"))]
    for run in finished:
        key = f"{run.parent.name}/{run.name}"
        if key in done:
            continue
        model, cfg = load_trained(run / "final.pt")
        probs, labels = [], []
        with torch.no_grad():
            for x, y in test_dl:
                with torch.autocast("cuda", dtype=torch.float16):
                    probs.append(model(x).float().softmax(1))
                labels.append(y)
        probs, labels = torch.cat(probs), torch.cat(labels)
        acc = (probs.argmax(1) == labels).float().mean().item()
        loss = F.nll_loss(probs.clamp_min(1e-12).log(), labels).item()
        pred_dir = RES / "preds" / run.parent.name
        pred_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pred_dir / f"{run.name}.npz",
                            probs=probs.cpu().numpy().astype(np.float16), labels=labels.cpu().numpy())
        with open(out_csv, "a", newline="") as f:
            csv.writer(f).writerow([key, f"{acc:.4f}", f"{loss:.4f}"])
        print(f"{key:32s} test acc {acc:.4f}")
        del model
    print(f"Kaydedildi: {out_csv}")


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]] or RUN_DIRS)
