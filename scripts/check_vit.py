"""ViT'nin doğruluk testleri: python scripts/check_vit.py

PyTorch'un hazır fonksiyonları (Conv2d, F.scaled_dot_product_attention) burada SADECE
kendi yazdığımız kodu doğrulamak için referans olarak kullanılıyor, modelde değil.
"""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.vit import ViT, PatchEmbed, MultiHeadSelfAttention, count_params
from src.data import get_loaders

torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def test_patch_embed():
    pe = PatchEmbed(32, 4, 3, 192)
    x = torch.randn(2, 3, 32, 32)
    # Aynı ağırlıkları kernel=stride=4 olan bir Conv2d'ye kopyala.
    conv = torch.nn.Conv2d(3, 192, kernel_size=4, stride=4)
    # Linear'ın girdisi (patch_y, patch_x, kanal) sırasında düzleştirildi -> conv ağırlığına (out, kanal, y, x) çevir
    conv.weight.data = pe.proj.weight.data.reshape(192, 4, 4, 3).permute(0, 3, 1, 2)
    conv.bias.data = pe.proj.bias.data
    ref = conv(x).flatten(2).transpose(1, 2)                     # (2, 64, 192)
    err = (pe(x) - ref).abs().max().item()
    assert err < 1e-5, err
    print(f"[OK] PatchEmbed == Conv2d(kernel=stride=4)          maks. fark {err:.1e}")


def test_attention():
    attn = MultiHeadSelfAttention(192, 6).eval()
    x = torch.randn(2, 65, 192)
    ours = attn(x)
    # Referans: aynı Q/K/V'yi PyTorch'un hazır attention fonksiyonuna ver
    q, k, v = attn.qkv(x).reshape(2, 65, 3, 6, 32).permute(2, 0, 3, 1, 4)
    ref = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(2, 65, 192)
    ref = attn.proj(ref)
    err = (ours - ref).abs().max().item()
    assert err < 1e-5, err
    print(f"[OK] Kendi attention'ımız == F.scaled_dot_product_attention  maks. fark {err:.1e}")

    attn.keep_attn = True
    attn(x)
    rows = attn.last_attn.sum(-1)
    assert torch.allclose(rows, torch.ones_like(rows), atol=1e-5)
    print("[OK] Attention ağırlıkları her satırda toplam 1 (softmax son eksende)")


def test_shapes_and_params():
    print("\nVarsayılan ViT'nin her adımdaki çıktı şekli (B=2):")
    model = ViT()
    model(torch.randn(2, 3, 32, 32), verbose=True)

    print("\nParametre sayıları (ablation varyantları):")
    configs = {
        "varsayılan (p4, d8, h6, learned)": {},
        "patch 8": dict(patch_size=8),
        "pos. emb. sinusoidal": dict(pos_emb="sinusoidal"),
        "pos. emb. yok": dict(pos_emb="none"),
        "depth 4": dict(depth=4),
        "depth 12": dict(depth=12),
        "heads 3": dict(num_heads=3),
        "heads 12": dict(num_heads=12),
    }
    for name, cfg in configs.items():
        m = ViT(**cfg)
        y = m(torch.randn(2, 3, 32, 32))
        assert y.shape == (2, 10)
        print(f"  {name:34s} {count_params(m) / 1e6:5.2f}M   token sayısı: {m.patch_embed.num_patches + 1}")


def test_overfit():
    """Model bir şey öğrenebiliyor mu? 64 görüntülük tek bir batch'i ezberleyebilmeli (loss -> ~0)."""
    _, val_dl, _ = get_loaders(fraction=0.10, aug="none")
    x, y = next(iter(val_dl))
    x, y = x[:64], y[:64]
    model = ViT().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    t = time.time()
    for step in range(301):
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0:
            acc = (model(x).argmax(1) == y).float().mean().item()
            print(f"  adım {step:3d}  loss {loss.item():.4f}  accuracy {acc:.2f}")
    assert loss.item() < 0.05 and acc == 1.0, "model tek batch'i bile ezberleyemedi -> bir hata var"
    print(f"[OK] Overfit testi geçti ({time.time() - t:.1f}s, {dev})")


if __name__ == "__main__":
    test_patch_embed()
    test_attention()
    test_shapes_and_params()
    print("\nOverfit testi (64 görüntü, 300 adım):")
    test_overfit()
