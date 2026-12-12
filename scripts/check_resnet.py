"""ResNet testleri + ViT ile hız karşılaştırması: python scripts/check_resnet.py"""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import get_loaders
from src.resnet import ResNet18
from src.vit import ViT, count_params

torch.manual_seed(0)
dev = "cuda"


def test_shapes_and_params():
    print("ResNet-18'in her adımdaki çıktı şekli (B=2, width=36):")
    ResNet18()(torch.randn(2, 3, 32, 32), verbose=True)

    print("\nGenişliğe göre parametre sayısı:")
    for w in (32, 36, 64):
        note = {36: "  <- bizim seçimimiz (ViT: %.2fM)" % (count_params(ViT()) / 1e6),
                64: "  <- orijinal ResNet-18 genişliği"}.get(w, "")
        print(f"  width={w:2d}  {count_params(ResNet18(width=w)) / 1e6:5.2f}M{note}")


def test_overfit():
    _, val_dl, _ = get_loaders(fraction=0.10, aug="none")
    x, y = next(iter(val_dl))
    x, y = x[:64], y[:64]
    model = ResNet18().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(201):
        model.train()
        with torch.autocast(dev, dtype=torch.float16):
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0:
            model.eval()  # BatchNorm eval modunda: eğitimde öğrendiği istatistiklerle tahmin
            with torch.no_grad():
                acc = (model(x).argmax(1) == y).float().mean().item()
            print(f"  adım {step:3d}  loss {loss.item():.4f}  accuracy (eval modu) {acc:.2f}")
    assert loss.item() < 0.05, "ResNet tek batch'i ezberleyemedi"
    print("[OK] Overfit testi geçti")


def speed():
    """Tam bir epoch'un (351 batch x 128) tahmini süresi: 30 adım ölç, oranla."""
    train_dl, _, _ = get_loaders(fraction=1.0, aug="standard")
    for name, model in (("ViT", ViT()), ("ResNet-18", ResNet18())):
        model = model.to(dev).train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        it = iter(train_dl)
        times = []
        for step in range(40):
            x, y = next(it)
            torch.cuda.synchronize(); t = time.time()
            with torch.autocast(dev, dtype=torch.float16):
                loss = F.cross_entropy(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            torch.cuda.synchronize()
            if step >= 10:  # ilk adımlar ısınma (CUDA kernel seçimi), sayma
                times.append(time.time() - t)
        per_epoch = sum(times) / len(times) * len(train_dl)
        print(f"  {name:10s} ~{per_epoch:5.1f} s/epoch  ->  50 epoch ~{per_epoch * 50 / 60:4.1f} dk")


if __name__ == "__main__":
    test_shapes_and_params()
    print("\nOverfit testi (64 görüntü, 200 adım):")
    test_overfit()
    print("\nHız (%100 veri, batch 128, mixed precision):")
    speed()
