"""
Veri yükleme. Bütün koşular veriyi buradan alır -> herkes aynı split'i ve aynı ön işlemeyi kullanır.

Tasarım kararı: Veri setinin TAMAMI GPU belleğine konur (45k x 3x32x32 uint8 ≈ 140 MB) ve
augmentation GPU'da, batch halinde yapılır. Neden?
  * Küçük görüntülerde darboğaz model değil, CPU'daki veri hazırlama ve CPU->GPU kopyasıdır.
  * Windows + Python 3.15'te PyTorch'un çok süreçli DataLoader'ı çalışmıyor; bu yöntem hiç
    worker gerektirmez. Colab'da da aynen çalışır.

Kullanım:
    from src.data import get_loaders
    train_dl, val_dl, test_dl = get_loaders(fraction=0.10, aug="standard", batch_size=128)
    for x, y in train_dl:   # x: (B,3,32,32) normalize edilmiş float, y: (B,) etiket — ikisi de GPU'da
        ...

fraction : 0.10 / 0.25 / 0.50 / 1.0  -> hangi train alt kümesi
aug      : "none"     -> sadece normalize
           "standard" -> 4 px padding + rastgele 32x32 kırpma + yatay çevirme
           "strong"   -> standard + RandAugment   (Mixup/CutMix train loop'ta eklenecek)
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SPLITS = ROOT / "splits.npz"

FRACTION_KEYS = {1.0: "train", 0.50: "sub50", 0.25: "sub25", 0.10: "sub10"}
CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")


def load_splits():
    if not SPLITS.exists():
        raise FileNotFoundError("splits.npz yok — önce: python scripts/make_splits.py")
    return dict(np.load(SPLITS))


def _to_tensor(images_hwc_uint8, device):
    """numpy (N,32,32,3) uint8  ->  torch (N,3,32,32) uint8, GPU'da"""
    return torch.from_numpy(images_hwc_uint8).permute(0, 3, 1, 2).contiguous().to(device)


# ---------------- GPU augmentation ----------------

def random_crop(x, padding=4):
    """Her görüntüyü 4 px sıfırla doldur, sonra her biri için AYRI rastgele bir 32x32 pencere kes."""
    B, C, H, W = x.shape
    xp = F.pad(x, (padding,) * 4)                                   # (B,C,H+8,W+8)
    dy = torch.randint(0, 2 * padding + 1, (B,), device=x.device)  # her görüntü için ayrı kaydırma
    dx = torch.randint(0, 2 * padding + 1, (B,), device=x.device)
    rows = (dy[:, None] + torch.arange(H, device=x.device))        # (B,H)
    cols = (dx[:, None] + torch.arange(W, device=x.device))        # (B,W)
    b = torch.arange(B, device=x.device)[:, None, None]
    # Gelişmiş indeksleme ile hepsini tek seferde kes -> (B,H,W,C) -> (B,C,H,W)
    # .contiguous(): permute sonrası bellek "channels_last" düzeninde kalıyor; bu düzende cuDNN
    # bu GPU'da ResNet'i ~4 kat yavaş çalıştırıyor. Standart düzene geri çeviriyoruz.
    return xp.permute(0, 2, 3, 1)[b, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2).contiguous()


def random_hflip(x):
    """Her görüntüyü %50 olasılıkla yatay çevir."""
    flip = torch.rand(x.shape[0], device=x.device) < 0.5
    return torch.where(flip[:, None, None, None], x.flip(3), x)


class GPULoader:
    """DataLoader yerine geçer: GPU'daki tensörlerden karıştırılmış batch'ler üretir."""

    def __init__(self, images_u8, labels, mean, std, batch_size, train, aug="none", drop_last=False):
        self.x, self.y = images_u8, labels
        self.mean = torch.tensor(mean, dtype=torch.float32, device=images_u8.device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32, device=images_u8.device).view(1, 3, 1, 1)
        self.bs, self.train, self.aug, self.drop_last = batch_size, train, aug, drop_last
        if aug == "strong":
            from torchvision.transforms import v2
            self.randaug = v2.RandAugment(num_ops=2, magnitude=9)

    def __len__(self):
        n = len(self.y)
        return n // self.bs if self.drop_last else -(-n // self.bs)

    def _augment(self, x):                       # x: uint8 (B,3,32,32)
        if self.aug in ("standard", "strong"):
            x = random_hflip(random_crop(x))
        if self.aug == "strong":
            # RandAugment bir batch'e aynı işlemi uygular; çeşitlilik için 16'lık parçalara ayrı uygula
            x = torch.cat([self.randaug(chunk) for chunk in x.split(16)])
        return x

    def __iter__(self):
        n = len(self.y)
        order = torch.randperm(n, device=self.x.device) if self.train else torch.arange(n, device=self.x.device)
        for i in range(len(self)):
            idx = order[i * self.bs:(i + 1) * self.bs]
            x = self.x[idx]
            if self.train:
                x = self._augment(x)
            # Val/test'e ASLA augmentation yok: değerlendirme deterministik olmalı
            x = (x.float() / 255.0 - self.mean) / self.std
            yield x, self.y[idx]


def get_loaders(fraction=1.0, aug="standard", batch_size=128, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    s = load_splits()
    train_raw = CIFAR10(DATA_DIR, train=True, download=True)
    test_raw = CIFAR10(DATA_DIR, train=False, download=True)

    x_all = _to_tensor(train_raw.data, device)
    y_all = torch.tensor(train_raw.targets, device=device)
    tr_idx = torch.from_numpy(s[FRACTION_KEYS[fraction]]).to(device)
    va_idx = torch.from_numpy(s["val"]).to(device)

    common = dict(mean=s["mean"], std=s["std"])
    train_dl = GPULoader(x_all[tr_idx], y_all[tr_idx], batch_size=batch_size, train=True,
                         aug=aug, drop_last=True, **common)
    val_dl = GPULoader(x_all[va_idx], y_all[va_idx], batch_size=512, train=False, **common)
    test_dl = GPULoader(_to_tensor(test_raw.data, device), torch.tensor(test_raw.targets, device=device),
                        batch_size=512, train=False, **common)
    return train_dl, val_dl, test_dl
