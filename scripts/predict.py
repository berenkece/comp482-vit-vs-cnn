"""Eğitilmiş modellerle görüntüler üzerinde tahmin yap, sonucu resim olarak kaydet.

Varsayılan: %100 veriyle eğitilmiş ResNet ve ViT (seed 0) yan yana.

Kendi fotoğrafların (tek tek ya da bir klasör):
    python scripts/predict.py --images kedi.jpg araba.png
    python scripts/predict.py --folder benim_resimlerim
Validation setinden rastgele 16 görüntü:
    python scripts/predict.py --n 16 --seed 5
Başka koşular (runs/ altındaki isimler; Colab koşuları için başına runs_colab/ yaz):
    python scripts/predict.py --runs resnet_f10_s0 vit_f10_s0 distill_f10_s0 --folder benim_resimlerim
    python scripts/predict.py --runs runs_colab/vit_patch8_s0 runs_colab/vit_posnone_s0

Fotoğraf önce ortadan kare kırpılır, sonra 32x32'ye küçültülür (CIFAR boyutu).
Not: Test seti bilerek kullanılmıyor, o sadece en sondaki final değerlendirme için.
Çıktı: figures/predictions.png  (validation'da yeşil = doğru, kırmızı = yanlış)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import CLASSES, get_loaders, load_splits
from src.models import load_trained

TR = {"airplane": "uçak", "automobile": "otomobil", "bird": "kuş", "cat": "kedi", "deer": "geyik",
      "dog": "köpek", "frog": "kurbağa", "horse": "at", "ship": "gemi", "truck": "kamyon"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def short(run):
    """resnet_full_s0 -> ResNet, distill_f10_s1 -> Distill ..."""
    head = Path(run).name.split("_")[0]
    return {"resnet": "ResNet", "vit": "ViT", "distill": "Distill"}.get(head, run)


def load_photo(path):
    """Ortadan kare kırp, 32x32'ye küçült."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.array(im.resize((32, 32), Image.BICUBIC))


def make_grid(images_u8, captions, colors, out_path, cols=8, scale=5):
    """images_u8: (N,3,32,32) uint8 -> büyütülmüş görüntüler + altında yazı."""
    s = 32 * scale
    n_lines = max(c.count("\n") + 1 for c in captions)
    cap_h = 16 * n_lines + 6
    cols = min(cols, len(images_u8))
    rows = -(-len(images_u8) // cols)
    canvas = Image.new("RGB", (cols * s, rows * (s + cap_h)), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
    for i, (img, cap, col) in enumerate(zip(images_u8, captions, colors)):
        r, c = divmod(i, cols)
        pil = Image.fromarray(img.permute(1, 2, 0).cpu().numpy()).resize((s, s), Image.NEAREST)
        canvas.paste(pil, (c * s, r * (s + cap_h)))
        draw.multiline_text((c * s + 4, r * (s + cap_h) + s + 2), cap, fill=col, font=font, spacing=3)
    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["resnet_full_s0", "vit_full_s0"],
                    help="runs/ altındaki koşu isimleri")
    ap.add_argument("--images", nargs="*", help="kendi görüntü dosyaların")
    ap.add_argument("--folder", help="içindeki tüm jpg/png'ler denenir")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=None, help="boş bırakılırsa her seferinde farklı görüntüler")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models = {}
    for run in args.runs:
        path = (ROOT / run if "/" in run else ROOT / "runs" / run) / "final.pt"
        if not path.exists():
            sys.exit(f"Bulunamadı: {path} (koşu bitmemiş olabilir)")
        models[run] = load_trained(path, dev)[0]

    s = load_splits()
    mean = torch.tensor(s["mean"], dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(s["std"], dtype=torch.float32, device=dev).view(1, 3, 1, 1)

    files = list(args.images or [])
    if args.folder:
        files += sorted(str(p) for p in Path(args.folder).iterdir() if p.suffix.lower() in IMG_EXT)
    if files:
        x_u8 = torch.from_numpy(np.stack([load_photo(p) for p in files])).permute(0, 3, 1, 2).to(dev)
        y, names = None, [Path(p).name for p in files]
    else:
        _, val_dl, _ = get_loaders(fraction=0.10, aug="none", device=dev)
        g = torch.Generator().manual_seed(args.seed) if args.seed is not None else None
        idx = torch.randperm(len(val_dl.y), generator=g)[: args.n].to(dev)
        x_u8, y, names = val_dl.x[idx], val_dl.y[idx], None

    x = (x_u8.float() / 255 - mean) / std
    with torch.no_grad():
        probs = {run: m(x).softmax(1) for run, m in models.items()}

    captions, colors = [], []
    correct = {run: 0 for run in models}
    for i in range(len(x_u8)):
        stem = Path(names[i]).stem if y is None else ""
        head = f"gerçek: {TR[CLASSES[y[i]]]}" if y is not None else (stem if len(stem) <= 16 else "…" + stem[-15:])
        lines, row = [head], [f"{head:18s}"]
        all_ok = True
        for run, p in probs.items():
            top_p, top_i = p[i].topk(2)
            pred = CLASSES[top_i[0]]
            ok = y is not None and pred == CLASSES[y[i]]
            correct[run] += ok
            all_ok &= ok
            mark = ("✓" if ok else "✗") if y is not None else " "
            lines.append(f"{short(run)}: {TR[pred]} %{top_p[0] * 100:.0f}")
            row.append(f"{mark} {short(run):7s} {TR[pred]:9s} %{top_p[0] * 100:4.1f} "
                       f"(2.: {TR[CLASSES[top_i[1]]]} %{top_p[1] * 100:.0f})")
        captions.append("\n".join(lines))
        colors.append((0, 0, 0) if y is None else (0, 130, 0) if all_ok else (200, 0, 0))
        print(" | ".join(row))

    if y is not None:
        print()
        for run, c in correct.items():
            print(f"{run}: {c}/{len(x_u8)} doğru")

    out = ROOT / "figures" / "predictions.png"
    make_grid(x_u8, captions, colors, out)
    print(f"Kaydedildi: {out}")


if __name__ == "__main__":
    main()
