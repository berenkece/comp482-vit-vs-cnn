"""
Ortak eğitim kodu — ViT, ResNet ve distillation koşularının HEPSİ bu dosyadan geçer (adil protokol).

Bir koşu = bir config sözlüğü. Örnek:
    run({"name": "vit_full_s0", "model": "vit", "fraction": 1.0, "aug": "standard", "seed": 0})

Her koşu runs/<name>/ klasörüne yazar:
    config.json   koşunun tüm ayarları
    log.csv       her epoch: train/val loss + accuracy, lr, süre   -> learning curve'ler buradan
    last.pt       her epoch sonunda checkpoint (kesilirse buradan devam edilir)
    final.pt      eğitim bitince son model (analizde bu kullanılır)
    summary.json  özet: son val accuracy, toplam süre, GPU adı

Ortak protokol (iki model için de aynı):
    AdamW (lr 1e-3, weight decay 0.05), 5 epoch lineer warmup + cosine azalma, batch 128,
    mixed precision (fp16), gradient clipping 1.0, 50 epoch.
    Model seçimi YOK: son epoch'taki model kullanılır (test setine bakarak seçim yapılmaz).
"""
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data import get_loaders
from src.models import build_model, load_trained
from src.vit import count_params

ROOT = Path(__file__).resolve().parents[1]

DEFAULTS = dict(
    model="vit", model_kwargs={}, fraction=1.0, aug="standard", seed=0,
    epochs=50, batch_size=128, lr=1e-3, weight_decay=0.05, warmup_epochs=5, grad_clip=1.0,
    teacher=None,          # distillation için: öğretmen koşusunun adı, ör. "resnet_f10_s0"
    distill="hard",        # "hard": öğretmenin argmax'ı (DeiT) | "soft": öğretmenin olasılıkları (Hinton)
    distill_tau=4.0,       # soft distillation sıcaklığı (temperature)
)


# ---------------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_at(step, total_steps, warmup_steps, base_lr):
    """Warmup: 0'dan base_lr'ye lineer çıkış. Sonra cosine ile 0'a iniş."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))


def make_optimizer(model, lr, wd):
    """Weight decay sadece ağırlık matrislerine/conv filtrelerine uygulanır.
    Bias, LayerNorm/BatchNorm, CLS token ve positional embedding'e uygulanmaz (standart uygulama:
    bunları sıfıra çekmek modele fayda sağlamaz, zarar verebilir)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name in ("cls_token", "pos_embed"):
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                              {"params": no_decay, "weight_decay": 0.0}], lr=lr)


def mixup_cutmix(x, y, mixup_alpha=0.8, cutmix_alpha=1.0):
    """Strong augmentation'ın ikinci yarısı. Her batch'te yarı yarıya ihtimalle:
      Mixup : iki görüntüyü saydam şekilde üst üste koy:   x = lam*x1 + (1-lam)*x2
      CutMix: bir görüntüden dikdörtgen kesip diğerine yapıştır, lam = kalan alan oranı
    Etiket de aynı oranda karışır: loss = lam*CE(y1) + (1-lam)*CE(y2)."""
    perm = torch.randperm(x.shape[0], device=x.device)
    if random.random() < 0.5:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        x = lam * x + (1 - lam) * x[perm]
    else:
        lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
        H, W = x.shape[2:]
        cut_h, cut_w = int(H * math.sqrt(1 - lam)), int(W * math.sqrt(1 - lam))
        cy, cx = np.random.randint(H), np.random.randint(W)
        y1, y2 = max(cy - cut_h // 2, 0), min(cy + cut_h // 2, H)
        x1, x2 = max(cx - cut_w // 2, 0), min(cx + cut_w // 2, W)
        x = x.clone()
        x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam = 1 - (y2 - y1) * (x2 - x1) / (H * W)     # kenardan taşma olduysa gerçek alana göre düzelt
    return x, y, y[perm], lam


@torch.no_grad()
def evaluate(model, dl):
    model.eval()
    loss_sum = correct = n = 0
    for x, y in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        loss_sum += F.cross_entropy(logits.float(), y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return loss_sum / n, correct / n


# ---------------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------------
def run(cfg, out_root=None, stop_after=None):
    """Bir koşuyu baştan ya da kaldığı yerden çalıştırır. Bitmişse hiçbir şey yapmaz.
    stop_after: (sadece test için) bu kadar epoch sonra dur, 'kesinti' taklidi."""
    cfg = {**DEFAULTS, **cfg}
    out = Path(out_root or ROOT / "runs") / cfg["name"]
    if (out / "summary.json").exists():
        print(f"[atla] {cfg['name']} zaten bitmiş")
        return json.loads((out / "summary.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    torch.backends.cudnn.benchmark = True   # en hızlı conv algoritmasını seç (ResNet'i ~4x hızlandırıyor)
    set_seed(cfg["seed"])

    train_dl, val_dl, _ = get_loaders(cfg["fraction"], cfg["aug"], cfg["batch_size"])
    model = build_model(cfg).cuda()
    opt = make_optimizer(model, cfg["lr"], cfg["weight_decay"])
    scaler = torch.amp.GradScaler()

    teacher = None
    if cfg["teacher"]:
        # Distillation: öğretmen önceden eğitilmiş, DONDURULMUŞ; sadece tahmin üretir, öğrenmez
        teacher, _ = load_trained(Path(out_root or ROOT / "runs") / cfg["teacher"] / "final.pt")
        for p in teacher.parameters():
            p.requires_grad_(False)

    steps_per_epoch = len(train_dl)
    total_steps = cfg["epochs"] * steps_per_epoch
    warmup_steps = cfg["warmup_epochs"] * steps_per_epoch
    start_epoch, train_time = 0, 0.0

    # ---- Kaldığı yerden devam ----
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cuda", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, train_time = ck["epoch"], ck["train_time"]
        # RNG durumları CPU tensörü olmalı (map_location="cuda" onları GPU'ya taşımış olabilir)
        torch.set_rng_state(ck["rng_cpu"].cpu()); torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        np.random.set_state(ck["rng_np"]); random.setstate(ck["rng_py"])
        print(f"[devam] {cfg['name']}: epoch {start_epoch}'dan devam ediliyor")
    else:
        with open(out / "log.csv", "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time_s"])

    n_params = count_params(model)
    print(f"[başla] {cfg['name']} | {cfg['model']} {n_params / 1e6:.2f}M | veri %{cfg['fraction'] * 100:.0f} "
          f"| aug={cfg['aug']} | seed={cfg['seed']} | teacher={cfg['teacher']} | {cfg['epochs']} epoch", flush=True)

    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        torch.cuda.synchronize()
        t0 = time.time()
        loss_sum = acc_sum = n = 0.0
        for i, (x, y) in enumerate(train_dl):
            step = epoch * steps_per_epoch + i
            lr = lr_at(step, total_steps, warmup_steps, cfg["lr"])
            for g in opt.param_groups:
                g["lr"] = lr

            mixing = cfg["aug"] == "strong"
            if mixing:
                x, y_a, y_b, lam = mixup_cutmix(x, y)

            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
                if mixing:
                    loss = lam * F.cross_entropy(logits, y_a) + (1 - lam) * F.cross_entropy(logits, y_b)
                elif teacher is not None:
                    with torch.no_grad():
                        t_logits = teacher(x)
                    if cfg["distill"] == "soft":
                        # Soft distillation (Hinton 2015): öğretmenin T ile yumuşatılmış olasılık dağılımını
                        # taklit et. KL(öğretmen || öğrenci); T² gradyan ölçeğini T'den bağımsız tutar.
                        T = cfg["distill_tau"]
                        kd = F.kl_div(F.log_softmax(logits.float() / T, dim=1),
                                      F.softmax(t_logits.float() / T, dim=1), reduction="batchmean") * T * T
                        loss = 0.5 * F.cross_entropy(logits, y) + 0.5 * kd
                    else:
                        # Hard distillation (DeiT): yarı gerçek etiket, yarı öğretmenin tahmin ettiği sınıf
                        loss = 0.5 * F.cross_entropy(logits, y) + 0.5 * F.cross_entropy(logits, t_logits.argmax(1))
                else:
                    loss = F.cross_entropy(logits, y)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)                                     # clipping gerçek gradyan üzerinde yapılmalı
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()

            with torch.no_grad():
                pred = logits.argmax(1)
                acc = (lam * (pred == y_a).float().mean() + (1 - lam) * (pred == y_b).float().mean()
                       if mixing else (pred == y).float().mean())
            loss_sum += loss.item() * len(y)
            acc_sum += acc.item() * len(y)
            n += len(y)

        torch.cuda.synchronize()
        epoch_time = time.time() - t0
        train_time += epoch_time
        val_loss, val_acc = evaluate(model, val_dl)

        with open(out / "log.csv", "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1, f"{loss_sum / n:.4f}", f"{acc_sum / n:.4f}",
                                    f"{val_loss:.4f}", f"{val_acc:.4f}", f"{lr:.2e}", f"{epoch_time:.1f}"])
        print(f"  epoch {epoch + 1:2d}/{cfg['epochs']}  train loss {loss_sum / n:.3f} acc {acc_sum / n:.3f}  |  "
              f"val loss {val_loss:.3f} acc {val_acc:.3f}  |  {epoch_time:.1f}s", flush=True)

        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch + 1, "train_time": train_time,
                    "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(),
                    "rng_np": np.random.get_state(), "rng_py": random.getstate()}, out / "last.pt")

        if stop_after is not None and epoch + 1 - start_epoch >= stop_after and epoch + 1 < cfg["epochs"]:
            print(f"[dur] test amaçlı {stop_after} epoch sonra durduruldu")
            return None

    # ---- Bitti ----
    if start_epoch >= cfg["epochs"]:      # son epoch kaydedildikten hemen sonra kesilmişse
        val_loss, val_acc = evaluate(model, val_dl)
    torch.save({"model": model.state_dict(), "config": cfg}, out / "final.pt")
    summary = dict(name=cfg["name"], val_acc=val_acc, val_loss=val_loss, params=n_params,
                   train_time_min=round(train_time / 60, 2), gpu=torch.cuda.get_device_name(0),
                   epochs=cfg["epochs"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "last.pt").unlink()                                   # yer kaplamasın, final.pt yeterli
    print(f"[bitti] {cfg['name']}: val acc {val_acc:.4f}, süre {train_time / 60:.1f} dk", flush=True)

    del model, teacher, opt
    torch.cuda.empty_cache()
    return summary
