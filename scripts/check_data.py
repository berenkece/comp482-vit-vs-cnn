"""Veri yükleyicinin çalıştığını kontrol eder: python scripts/check_data.py
Çıktı olarak figures/aug_examples.png kaydeder (üst satır: orijinal, alt satırlar: augmentation)."""
import sys
import time
from pathlib import Path

import torch
from torchvision.utils import save_image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import get_loaders, random_crop, CLASSES


def main():
    # 1) Kırpma doğru mu? Kaydırma tam ortadaysa (4,4) sonuç orijinal görüntü olmalı.
    x = torch.randint(0, 256, (5, 3, 32, 32), dtype=torch.uint8)
    torch.manual_seed(0)
    out = random_crop(x)
    assert out.shape == x.shape
    xp = torch.nn.functional.pad(x, (4,) * 4)
    torch.manual_seed(0)
    dy = torch.randint(0, 9, (5,)); dx = torch.randint(0, 9, (5,))
    for i in range(5):
        assert torch.equal(out[i], xp[i, :, dy[i]:dy[i] + 32, dx[i]:dx[i] + 32]), "kırpma hatalı"
    print("random_crop doğrulandı")

    # 2) Her oran için batch şekli, batch sayısı ve bir epoch'un süresi
    for frac in (0.10, 1.0):
        tr, va, te = get_loaders(fraction=frac, aug="standard", batch_size=128)
        torch.cuda.synchronize(); t = time.time()
        n = sum(len(y) for _, y in tr)
        torch.cuda.synchronize()
        print(f"fraction={frac:.2f} | train/val/test batch: {len(tr)}/{len(va)}/{len(te)} "
              f"| 1 epoch veri: {time.time() - t:.2f}s ({n} görüntü)")
    xb, yb = next(iter(tr))
    print(f"batch {tuple(xb.shape)} {xb.device} | normalize sonrası ortalama ~0, std ~1: "
          f"{xb.mean():.3f}, {xb.std():.3f}")

    # 3) Gözle kontrol: aynı 8 görüntünün orijinali + standard + strong augmentation
    rows = []
    for aug in ("none", "standard", "standard", "strong", "strong"):
        dl = get_loaders(fraction=0.10, aug=aug)[0]
        img = dl._augment(dl.x[:8]) if aug != "none" else dl.x[:8]
        rows.append(img.float() / 255)
    out_png = ROOT / "figures" / "aug_examples.png"
    out_png.parent.mkdir(exist_ok=True)
    save_image(torch.cat(rows), out_png, nrow=8, padding=2)
    print("Sınıflar:", [CLASSES[i] for i in dl.y[:8].tolist()])
    print(f"Kaydedildi: {out_png}  (satırlar: orijinal, standard x2, strong x2)")


if __name__ == "__main__":
    main()
