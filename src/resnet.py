"""
ResNet-18, CIFAR versiyonu — kendimiz yazıyoruz (torchvision'ınki kullanılmıyor).

ImageNet ResNet-18'den iki fark (He et al. 2016, CIFAR deneyleri):
  * Giriş katmanı 7x7 stride-2 conv + max-pool DEĞİL, 3x3 stride-1 conv.
    Neden: ImageNet görüntüsü 224x224, ilk katmanda 4 kat küçültmek sorun değil.
    CIFAR 32x32; aynısı yapılırsa daha ilk katmanda 8x8'e iner ve detay kaybolur.
  * Genişlik ayarlanabilir: orijinali 64 kanalla başlar (11.2M parametre). ViT ile adil karşılaştırma için
    width=36 ile ~3.5M parametreye indiriyoruz (ViT'imiz 3.58M).

Akış (width=36, B = batch):
    görüntü    (B, 3, 32, 32)
    stem       (B, 36, 32, 32)     3x3 conv + BatchNorm + ReLU
    layer1     (B, 36, 32, 32)     2 BasicBlock, boyut aynı
    layer2     (B, 72, 16, 16)     2 BasicBlock, kanal x2, boyut /2
    layer3     (B, 144, 8, 8)
    layer4     (B, 288, 4, 4)      <- Grad-CAM bu katmanın çıktısını kullanacak
    avg pool   (B, 288)            her kanalın 4x4'lük haritasının ortalaması
    fc         (B, 10)             10 sınıfın skorları (logits)

ResNet-18 = stem (1 conv) + 4 aşama x 2 blok x 2 conv (16 conv) + fc (1) = 18 katman.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """İki 3x3 conv + residual bağlantı:
        out = ReLU( BN(conv(ReLU(BN(conv(x))))) + shortcut(x) )
    shortcut: boyut ya da kanal sayısı değişiyorsa 1x1 conv ile x'i aynı şekle getirir, değişmiyorsa x'in kendisi.
    """

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        # bias=False: hemen ardından gelen BatchNorm zaten kendi kaydırma (beta) parametresini ekliyor
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):                               # (B, in_ch, H, W)
        out = F.relu(self.bn1(self.conv1(x)))           # (B, out_ch, H/stride, W/stride)
        out = self.bn2(self.conv2(out))                 # aynı şekil
        return F.relu(out + self.shortcut(x))           # residual: öğrenilen "fark" + girdinin kendisi


class ResNet18(nn.Module):
    def __init__(self, num_classes=10, width=36):
        super().__init__()
        w = width
        self.stem = nn.Sequential(
            nn.Conv2d(3, w, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(w),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._stage(w, w, stride=1)
        self.layer2 = self._stage(w, 2 * w, stride=2)
        self.layer3 = self._stage(2 * w, 4 * w, stride=2)
        self.layer4 = self._stage(4 * w, 8 * w, stride=2)
        self.fc = nn.Linear(8 * w, num_classes)
        self._init_weights()

    @staticmethod
    def _stage(in_ch, out_ch, stride):
        # Her aşamada 2 blok; sadece ilki küçültme (stride) ve kanal değişimini yapar
        return nn.Sequential(BasicBlock(in_ch, out_ch, stride), BasicBlock(out_ch, out_ch, 1))

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # He (Kaiming) başlatma: ReLU'lu ağlarda sinyalin katmanlar boyunca sönmemesi için
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Her bloğun son BN'ini 0'la başlat: başta her blok "kimlik fonksiyonu" gibi davranır,
        # eğitim daha kararlı başlar (Goyal et al. 2017'deki yaygın hile)
        for m in self.modules():
            if isinstance(m, BasicBlock):
                nn.init.zeros_(m.bn2.weight)

    def forward_features(self, x, verbose=False):
        def show(name, t):
            if verbose:
                print(f"  {name:28s} {tuple(t.shape)}")

        show("girdi", x)
        x = self.stem(x);   show("stem (3x3 conv)", x)
        x = self.layer1(x); show("layer1", x)
        x = self.layer2(x); show("layer2", x)
        x = self.layer3(x); show("layer3", x)
        x = self.layer4(x); show("layer4", x)
        return x                                        # (B, 8w, 4, 4) — Grad-CAM için

    def forward(self, x, verbose=False):
        x = self.forward_features(x, verbose)
        x = x.mean(dim=(2, 3))                          # global average pooling -> (B, 8w)
        logits = self.fc(x)                             # (B, 10)
        if verbose:
            print(f"  {'global avg pool':28s} {tuple(x.shape)}")
            print(f"  {'fc (logits)':28s} {tuple(logits.shape)}")
        return logits
