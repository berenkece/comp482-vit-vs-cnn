"""
Bütün deneylerin listesi ve sırayla çalıştırıcısı.

    python scripts/run_all.py --group A          # A grubunu çalıştır (biteni atlar, yarım kalanı sürdürür)
    python scripts/run_all.py --group B
    python scripts/run_all.py --group C          # soft distillation
    python scripts/run_all.py --status           # hangi koşu bitti / yarım / başlamadı
    python scripts/run_all.py --only vit_full_s0 # tek bir koşu

Grup A: ana karşılaştırma + data efficiency + distillation  (birbirine bağlı: öğretmenler buradan)
Grup B: ablation'lar + augmentation                         (bağımsız)
Grup C: soft distillation (A'daki ResNet öğretmenlerini kullanır)
İstediğin an Ctrl+C ile durdurabilirsin; aynı komut kaldığı yerden devam eder.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src  # noqa: F401,E402  (UTF-8 konsol)

FRAC_NAME = {1.0: "full", 0.50: "f50", 0.25: "f25", 0.10: "f10"}


def experiments():
    A, B = [], []
    # --- A1: ana karşılaştırma (%100, 3 seed) + A2: data efficiency (%10: 3 seed, %25/%50: 1 seed)
    for frac, seeds in ((1.0, (0, 1, 2)), (0.10, (0, 1, 2)), (0.25, (0,)), (0.50, (0,))):
        for s in seeds:
            for m in ("resnet", "vit"):
                A.append(dict(name=f"{m}_{FRAC_NAME[frac]}_s{s}", model=m, fraction=frac, seed=s))
    # --- A3: distillation — öğretmen: AYNI oran ve AYNI seed'le eğitilmiş ResNet (bu yüzden en sonda)
    for frac, seeds in ((0.10, (0, 1, 2)), (0.25, (0,)), (0.50, (0,)), (1.0, (0, 1, 2))):
        for s in seeds:
            A.append(dict(name=f"distill_{FRAC_NAME[frac]}_s{s}", model="vit", fraction=frac, seed=s,
                          teacher=f"resnet_{FRAC_NAME[frac]}_s{s}"))

    # --- B1: ViT ablation'ları (her biri tek bir ayarı değiştirir; karşılaştırma: vit_full_s0)
    for tag, kw in (("patch8", dict(patch_size=8)),
                    ("possin", dict(pos_emb="sinusoidal")),
                    ("posnone", dict(pos_emb="none")),
                    ("depth4", dict(depth=4)),
                    ("depth12", dict(depth=12)),
                    ("heads3", dict(num_heads=3)),
                    ("heads12", dict(num_heads=12))):
        B.append(dict(name=f"vit_{tag}_s0", model="vit", model_kwargs=kw, seed=0))
    # --- B2: augmentation (standard zaten ana koşularda var)
    for aug in ("none", "strong"):
        for m in ("vit", "resnet"):
            B.append(dict(name=f"{m}_aug{aug}_s0", model=m, aug=aug, seed=0))

    # --- C: soft distillation (hard'ın neden kazanç vermediğini anlamak için ek deney).
    # Aynı öğretmenler, aynı seed'ler; tek fark kayıp fonksiyonu. Önce %10 (hipotezin iddiası), sonra %100.
    C = []
    for frac in (0.10, 1.0):
        for s in (0, 1, 2):
            C.append(dict(name=f"soft_{FRAC_NAME[frac]}_s{s}", model="vit", fraction=frac, seed=s,
                          teacher=f"resnet_{FRAC_NAME[frac]}_s{s}", distill="soft"))
    return {"A": A, "B": B, "C": C}


def status(exps, runs_dir):
    for g, lst in exps.items():
        done = 0
        print(f"\nGrup {g}:")
        for e in lst:
            d = runs_dir / e["name"]
            if (d / "summary.json").exists():
                s = json.loads((d / "summary.json").read_text())
                state = f"✓ bitti   val acc {s['val_acc']:.4f}  ({s['train_time_min']:.1f} dk)"
                done += 1
            elif (d / "log.csv").exists():
                n = sum(1 for _ in open(d / "log.csv")) - 1
                total = json.loads((d / "config.json").read_text())["epochs"]
                state = f"… yarım   {n}/{total} epoch"
            else:
                state = "  başlamadı"
            print(f"  {e['name']:22s} {state}")
        print(f"  -> {done}/{len(lst)} bitti")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["A", "B", "C", "all"])
    ap.add_argument("--only", help="tek bir koşunun adı")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--epochs", type=int, help="(sadece debug) epoch sayısını değiştir")
    ap.add_argument("--out", help="(sadece debug) çıktı klasörü, varsayılan runs/")
    args = ap.parse_args()

    exps = experiments()
    runs_dir = Path(args.out) if args.out else ROOT / "runs"
    if args.status:
        return status(exps, runs_dir)

    if args.only:
        todo = [e for lst in exps.values() for e in lst if e["name"] == args.only]
        if not todo:
            sys.exit(f"böyle bir koşu yok: {args.only}")
    elif args.group:
        todo = exps["A"] + exps["B"] + exps["C"] if args.group == "all" else exps[args.group]
    else:
        ap.error("--group, --only ya da --status ver")

    from src.train import run
    for i, cfg in enumerate(todo, 1):
        if args.epochs:
            cfg = {**cfg, "epochs": args.epochs, "warmup_epochs": min(5, max(1, args.epochs // 2))}
        print(f"\n===== [{i}/{len(todo)}] =====")
        run(cfg, out_root=runs_dir)
    print("\nHepsi tamam.")
    status({k: v for k, v in exps.items() if any(e in v for e in todo)}, runs_dir)


if __name__ == "__main__":
    main()
