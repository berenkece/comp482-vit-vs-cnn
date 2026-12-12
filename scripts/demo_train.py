"""DEMO eğitim — resmi koşulardan biri DEĞİL. Sadece predict.py ile denemek için hızlı bir model üretir.
Resmi eğitim kodu C1 adımında (src/train.py) yazılacak.

Çalıştırma:  python scripts/demo_train.py --epochs 15
Çıktı:       checkpoints/demo_vit.pt
"""
import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import get_loaders
from src.vit import ViT


@torch.no_grad()
def evaluate(model, dl):
    model.eval()
    correct = n = 0
    for x, y in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            correct += (model(x).argmax(1) == y).sum().item()
        n += len(y)
    return correct / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    args = ap.parse_args()

    torch.manual_seed(0)
    train_dl, val_dl, _ = get_loaders(fraction=1.0, aug="standard", batch_size=128)
    model = ViT().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    total = args.epochs * len(train_dl)
    warmup = len(train_dl)  # 1 epoch warmup, sonra cosine
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / (total - warmup))))
    scaler = torch.amp.GradScaler()

    for ep in range(args.epochs):
        model.train()
        t = time.time()
        for x, y in train_dl:
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        print(f"epoch {ep + 1:2d}/{args.epochs}  loss {loss.item():.3f}  "
              f"val acc {evaluate(model, val_dl):.3f}  ({time.time() - t:.1f}s)", flush=True)

    out = ROOT / "checkpoints" / "demo_vit.pt"
    out.parent.mkdir(exist_ok=True)
    torch.save({"model": model.state_dict(), "config": {}}, out)
    print(f"Kaydedildi: {out}", flush=True)


if __name__ == "__main__":
    main()
