"""
E1–E2 + learning curve'ler: bütün koşuları toplayıp tablo ve grafik üretir.

    python scripts/make_results.py              # validation sonuçlarıyla (koşular sürerken ara bakış)
    python scripts/make_results.py --split test # test sonuçlarıyla (evaluate_test.py'den sonra, rapor için)

Çıktılar results/<split>/ altına:
    tables.md                 bütün tablolar (rapora kopyalanabilir)
    learning_curves.png/.pdf  ViT vs ResNet, train/val loss + accuracy (E9)
    data_efficiency.png/.pdf  accuracy vs veri oranı: ViT, ResNet, ViT+distillation (E2)
    distill_gain.png/.pdf     distillation kazancı vs veri oranı — HİPOTEZ grafiği (E2)
    ablations.png/.pdf        ViT ablation'ları (D4)
    augmentation.png/.pdf     augmentation x model (D5)
Eksik koşular atlanır; script koşular sürerken de çalıştırılabilir.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src  # noqa: F401  (UTF-8 konsol)

# Renk modele bağlı, sırası sabit (dataviz paleti: ilk 3 slot her çift için renk körlüğü testinden geçiyor)
COL = {"vit": "#257de0", "resnet": "#f47230", "distill": "#00b894"}
LABEL = {"vit": "ViT (scratch)", "resnet": "ResNet-18", "distill": "ViT + distillation"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
FRACS = [0.10, 0.25, 0.50, 1.0]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 7, "savefig.dpi": 200, "savefig.bbox": "tight",
})


# ------------------------------------------------------------------ veri toplama
def load_runs(runs_dir, split):
    test = {}
    if split == "test":
        f = ROOT / "results" / "test_results.csv"
        if not f.exists():
            sys.exit("results/test_results.csv yok — önce scripts/evaluate_test.py çalıştır")
        test = {r["name"]: float(r["test_acc"]) for r in csv.DictReader(open(f))}
    runs = []
    for d in sorted(Path(runs_dir).iterdir()):
        if not (d / "summary.json").exists():
            continue
        cfg = json.loads((d / "config.json").read_text())
        summ = json.loads((d / "summary.json").read_text())
        acc = test.get(d.name) if split == "test" else summ["val_acc"]
        if acc is None:
            continue
        log = list(csv.DictReader(open(d / "log.csv")))
        kind = ("distill" if cfg.get("teacher") else
                "ablation" if cfg.get("model_kwargs") else
                "aug" if cfg.get("aug", "standard") != "standard" else "base")
        runs.append(dict(name=d.name, cfg=cfg, acc=acc, kind=kind, log=log, summ=summ))
    return runs


def stats(vals):
    a = np.array(vals) * 100
    return a.mean(), (a.std(ddof=1) if len(a) > 1 else 0.0), len(a)


def fmt(vals):
    m, s, n = stats(vals)
    return f"{m:.2f} ± {s:.2f} (n={n})" if n > 1 else f"{m:.2f} (n=1)"


def group(runs, key):
    g = defaultdict(list)
    for r in runs:
        g[key(r)].append(r)
    return g


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"  {name}.png")


# ------------------------------------------------------------------ grafikler
def plot_learning_curves(base, out):
    full = [r for r in base if r["cfg"]["fraction"] == 1.0]
    if not full:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for m in ("vit", "resnet"):
        rs = [r for r in full if r["cfg"]["model"] == m]
        if not rs:
            continue
        n_ep = min(len(r["log"]) for r in rs)
        ep = np.arange(1, n_ep + 1)
        for ax, metric in zip(axes, ("loss", "acc")):
            for split, ls in (("train", "--"), ("val", "-")):
                ys = np.array([[float(row[f"{split}_{metric}"]) for row in r["log"][:n_ep]] for r in rs])
                if metric == "acc":
                    ys = ys * 100
                mu = ys.mean(0)
                ax.plot(ep, mu, ls, color=COL[m], label=f"{LABEL[m]} — {split}")
                if len(rs) > 1:
                    ax.fill_between(ep, ys.min(0), ys.max(0), color=COL[m], alpha=0.15, linewidth=0)
    axes[0].set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss")
    axes[1].set(xlabel="epoch", ylabel="accuracy (%)", title="Accuracy")
    for ax in axes:
        ax.title.set_color(TEXT)
    axes[1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Learning curves, 100% data (mean over seeds, band = min–max; train = dashed)",
                 color=TEXT, fontsize=10)
    save(fig, out, "learning_curves")


def series_by_fraction(rs):
    g = group(rs, lambda r: r["cfg"]["fraction"])
    xs = [f for f in FRACS if f in g]
    return xs, [stats([r["acc"] for r in g[f]]) for f in xs]


def plot_data_efficiency(base, distill, out):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    drawn = False
    for key, rs in (("resnet", [r for r in base if r["cfg"]["model"] == "resnet"]),
                    ("vit", [r for r in base if r["cfg"]["model"] == "vit"]),
                    ("distill", distill)):
        xs, st = series_by_fraction(rs)
        if not xs:
            continue
        drawn = True
        mu = [s[0] for s in st]
        sd = [s[1] for s in st]
        ax.errorbar([x * 100 for x in xs], mu, yerr=sd, color=COL[key], marker="o", capsize=3,
                    label=LABEL[key])
        ax.annotate(LABEL[key], (xs[-1] * 100, mu[-1]), xytext=(6, 0), textcoords="offset points",
                    color=TEXT, fontsize=8, va="center")
    if not drawn:
        return plt.close(fig)
    ax.set_xscale("log")
    ax.set_xticks([10, 25, 50, 100], ["10%", "25%", "50%", "100%"])
    ax.minorticks_off()
    ax.set(xlabel="fraction of training data (log scale)", ylabel="accuracy (%)")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Data efficiency (error bars = std over 3 seeds where available)", color=TEXT, fontsize=10)
    save(fig, out, "data_efficiency")


def distill_gains(base, distill):
    """Her oran ve seed için: distill(seed) − vit(seed). Eşleşen seed'ler üzerinden."""
    vit = {(r["cfg"]["fraction"], r["cfg"]["seed"]): r["acc"] for r in base if r["cfg"]["model"] == "vit"}
    gains = defaultdict(list)
    for r in distill:
        k = (r["cfg"]["fraction"], r["cfg"]["seed"])
        if k in vit:
            gains[k[0]].append(r["acc"] - vit[k])
    return gains


def plot_distill_gain(gains, out):
    if not gains:
        return
    xs = [f for f in FRACS if f in gains]
    st = [stats(gains[f]) for f in xs]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    pos = np.arange(len(xs))
    ax.bar(pos, [s[0] for s in st], yerr=[s[1] for s in st], width=0.55, color=COL["distill"],
           capsize=3, edgecolor="white", linewidth=2)
    ax.axhline(0, color=MUTED, linewidth=1)
    for p, s in zip(pos, st):
        ax.annotate(f"{s[0]:+.2f}" + (f"\n(n={s[2]})" if s[2] > 1 else ""), (p, s[0]),
                    xytext=(0, 4 if s[0] >= 0 else -4), textcoords="offset points",
                    ha="center", va="bottom" if s[0] >= 0 else "top", fontsize=8, color=TEXT)
    ax.set_xticks(pos, [f"{int(f * 100)}%" for f in xs])
    ax.set(xlabel="fraction of training data", ylabel="accuracy gain (pp)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Hypothesis: gain from ResNet-18 teacher\n(ViT + distillation − ViT, same seed)",
                 color=TEXT, fontsize=10)
    save(fig, out, "distill_gain")


ABL_NAMES = {"patch_size": "patch {}", "pos_emb": "pos. emb.: {}", "depth": "depth {}", "num_heads": "heads {}"}


def plot_ablations(base, abl, out):
    ref = [r for r in base if r["cfg"]["model"] == "vit" and r["cfg"]["fraction"] == 1.0 and r["cfg"]["seed"] == 0]
    if not abl or not ref:
        return []
    rows = [("baseline (p4, d8, h6, learned)", ref[0]["acc"] * 100)]
    for r in abl:
        (k, v), = r["cfg"]["model_kwargs"].items()
        rows.append((ABL_NAMES[k].format(v), r["acc"] * 100))
    fig, ax = plt.subplots(figsize=(5.6, 0.42 * len(rows) + 0.8))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [v for _, v in rows], height=0.6, color=[COL["vit"]] + [COL["vit"] + "99"] * (len(rows) - 1),
            edgecolor="white", linewidth=2)
    ax.axvline(rows[0][1], color=MUTED, linewidth=1, linestyle=":")
    for yy, (_, v) in zip(y, rows):
        d = v - rows[0][1]
        ax.annotate(f"{v:.2f}" + ("" if yy == y[0] else f"  ({d:+.2f})"), (v, yy), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [n for n, _ in rows])
    lo = min(v for _, v in rows)
    ax.set_xlim(max(0, lo - 10), max(v for _, v in rows) + 6)
    ax.set(xlabel="accuracy (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("ViT ablations (one factor at a time, 100% data, seed 0)", color=TEXT, fontsize=10)
    save(fig, out, "ablations")
    return rows


def plot_augmentation(base, aug, out):
    vals = {}
    for r in base:
        if r["cfg"]["fraction"] == 1.0 and r["cfg"]["seed"] == 0:
            vals[(r["cfg"]["model"], "standard")] = r["acc"] * 100
    for r in aug:
        vals[(r["cfg"]["model"], r["cfg"]["aug"])] = r["acc"] * 100
    if not aug:
        return vals
    levels = ["none", "standard", "strong"]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    w = 0.36
    for i, m in enumerate(("vit", "resnet")):
        xs = [j + (i - 0.5) * w for j, lv in enumerate(levels) if (m, lv) in vals]
        ys = [vals[(m, lv)] for lv in levels if (m, lv) in vals]
        ax.bar(xs, ys, width=w, color=COL[m], label=LABEL[m], edgecolor="white", linewidth=2)
        for x, yv in zip(xs, ys):
            ax.annotate(f"{yv:.1f}", (x, yv), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(3), levels)
    ax.set(xlabel="augmentation", ylabel="accuracy (%)")
    ax.set_ylim(min(vals.values()) - 10, max(vals.values()) + 4)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Augmentation strength (100% data, seed 0)", color=TEXT, fontsize=10)
    save(fig, out, "augmentation")
    return vals


# ------------------------------------------------------------------ tablolar
def write_tables(runs, base, distill, gains, abl_rows, aug_vals, out, split):
    L = [f"# Sonuçlar ({split} accuracy, %)\n"]
    L.append("## Ana karşılaştırma ve data efficiency\n")
    L.append("| Veri | ViT | ResNet-18 | ViT + distillation |\n|---|---|---|---|")
    for f in FRACS:
        cell = lambda rs: fmt([r["acc"] for r in rs]) if rs else "—"
        v = [r for r in base if r["cfg"]["model"] == "vit" and r["cfg"]["fraction"] == f]
        rn = [r for r in base if r["cfg"]["model"] == "resnet" and r["cfg"]["fraction"] == f]
        d = [r for r in distill if r["cfg"]["fraction"] == f]
        if v or rn or d:
            L.append(f"| {int(f * 100)}% | {cell(v)} | {cell(rn)} | {cell(d)} |")
    if gains:
        L.append("\n## Distillation kazancı (pp, aynı seed eşleştirmesiyle)\n")
        L.append("| Veri | Kazanç |\n|---|---|")
        for f in FRACS:
            if f in gains:
                m, s, n = stats(gains[f])
                L.append(f"| {int(f * 100)}% | {m:+.2f}" + (f" ± {s:.2f} (n={n})" if n > 1 else " (n=1)") + " |")
    if abl_rows:
        L.append("\n## ViT ablation'ları (100% veri, seed 0)\n")
        L.append("| Varyant | Accuracy | Fark |\n|---|---|---|")
        for n, v in abl_rows:
            L.append(f"| {n} | {v:.2f} | {v - abl_rows[0][1]:+.2f} |")
    if aug_vals:
        L.append("\n## Augmentation (100% veri, seed 0)\n")
        L.append("| Model | none | standard | strong |\n|---|---|---|---|")
        for m in ("vit", "resnet"):
            L.append(f"| {LABEL[m]} | " + " | ".join(
                f"{aug_vals[(m, lv)]:.2f}" if (m, lv) in aug_vals else "—" for lv in ("none", "standard", "strong")) + " |")
    L.append("\n## Bütün koşular\n")
    L.append("| Koşu | Accuracy | Parametre | Eğitim süresi (dk) | GPU |\n|---|---|---|---|---|")
    for r in runs:
        s = r["summ"]
        L.append(f"| {r['name']} | {r['acc'] * 100:.2f} | {s['params'] / 1e6:.2f}M | {s['train_time_min']:.1f} | {s['gpu']} |")
    (out / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("  tables.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    args = ap.parse_args()

    runs = load_runs(args.runs, args.split)
    out = ROOT / "results" / args.split
    out.mkdir(parents=True, exist_ok=True)
    base = [r for r in runs if r["kind"] == "base"]
    distill = [r for r in runs if r["kind"] == "distill"]
    abl = [r for r in runs if r["kind"] == "ablation"]
    aug = [r for r in runs if r["kind"] == "aug"]
    print(f"{len(runs)} bitmiş koşu bulundu ({args.split}). Çıktılar: {out}")

    plot_learning_curves(base, out)
    plot_data_efficiency(base, distill, out)
    gains = distill_gains(base, distill)
    plot_distill_gain(gains, out)
    abl_rows = plot_ablations(base, abl, out)
    aug_vals = plot_augmentation(base, aug, out)
    write_tables(runs, base, distill, gains, abl_rows, aug_vals, out, args.split)


if __name__ == "__main__":
    main()
