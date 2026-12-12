"""
Vision Transformer — SIFIRDAN.

Kullanılan PyTorch parçaları sadece temel yapı taşları: nn.Linear, nn.LayerNorm, nn.GELU, nn.Parameter.
nn.MultiheadAttention, nn.TransformerEncoder, F.scaled_dot_product_attention, timm vb. KULLANILMIYOR.

Akış (varsayılan ayarlarla, B = batch):
    görüntü        (B, 3, 32, 32)
    -> patch'ler   (B, 64, 48)      32/4=8 -> 8x8=64 patch, her biri 4*4*3=48 sayı
    -> embedding   (B, 64, 192)     her patch bir lineer katmanla 192 boyutlu vektöre
    -> + CLS       (B, 65, 192)     başa öğrenilen bir "özet" token'ı eklenir
    -> + pos. emb. (B, 65, 192)     her token'a konum bilgisi eklenir
    -> 8 x Block   (B, 65, 192)     attention + MLP, şekil değişmez
    -> CLS çıktısı (B, 192)         sadece CLS token'ı sınıflandırmaya gider
    -> head        (B, 10)          10 sınıfın skorları (logits)

Ablation'lar için ayarlanabilir: patch_size, depth, num_heads, pos_emb ("learned" | "sinusoidal" | "none").
"""
import math

import torch
import torch.nn as nn


# --------------------------------------------------------------------------------------
# 1) Patch embedding
# --------------------------------------------------------------------------------------
class PatchEmbed(nn.Module):
    """Görüntüyü p x p'lik örtüşmeyen parçalara böler, her parçayı düzleştirip lineer katmandan geçirir.

    Not: Bu, kernel_size = stride = p olan bir Conv2d ile matematiksel olarak AYNI şeydir
    (check_vit.py bunu test ediyor). Burada reshape ile açıkça yazıyoruz ki ne olduğu görünsün.
    """

    def __init__(self, img_size=32, patch_size=4, in_chans=3, dim=192):
        super().__init__()
        assert img_size % patch_size == 0, "görüntü boyutu patch boyutuna tam bölünmeli"
        self.p = patch_size
        self.grid = img_size // patch_size              # 32/4 = 8  -> 8x8 ızgara
        self.num_patches = self.grid ** 2               # 64
        self.proj = nn.Linear(patch_size * patch_size * in_chans, dim)   # 48 -> 192

    def forward(self, x):                               # x: (B, C, H, W) = (B, 3, 32, 32)
        B, C, H, W = x.shape
        p, g = self.p, self.grid
        x = x.reshape(B, C, g, p, g, p)                 # (B, 3, 8, 4, 8, 4): yüksekliği ve genişliği 8 blok x 4 piksele ayır
        x = x.permute(0, 2, 4, 3, 5, 1)                 # (B, 8, 8, 4, 4, 3): blok indeksleri öne, patch içi pikseller arkaya
        x = x.reshape(B, g * g, p * p * C)              # (B, 64, 48): her satır bir patch (soldan sağa, yukarıdan aşağı)
        return self.proj(x)                             # (B, 64, 192)


# --------------------------------------------------------------------------------------
# 2) Multi-head self-attention
# --------------------------------------------------------------------------------------
class MultiHeadSelfAttention(nn.Module):
    """Attention(Q,K,V) = softmax(Q K^T / sqrt(d_head)) V , her head için ayrı, sonra birleştirilir."""

    def __init__(self, dim=192, num_heads=6, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0, "dim, head sayısına tam bölünmeli"
        self.h = num_heads
        self.d = dim // num_heads                       # head boyutu: 192/6 = 32
        self.scale = self.d ** -0.5                     # 1/sqrt(32)
        self.qkv = nn.Linear(dim, 3 * dim)              # Q, K, V tek matris çarpımında: 192 -> 576
        self.proj = nn.Linear(dim, dim)                 # head'ler birleştikten sonraki çıkış projeksiyonu
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)
        self.keep_attn = False                          # True yapılırsa attention haritası saklanır (rollout için)
        self.last_attn = None

    def forward(self, x):                               # x: (B, N, dim) = (B, 65, 192)
        B, N, D = x.shape
        qkv = self.qkv(x)                               # (B, 65, 576)
        qkv = qkv.reshape(B, N, 3, self.h, self.d)      # (B, 65, 3, 6, 32): 576'yı Q/K/V x 6 head x 32'ye böl
        qkv = qkv.permute(2, 0, 3, 1, 4)                # (3, B, 6, 65, 32)
        q, k, v = qkv[0], qkv[1], qkv[2]                # her biri (B, 6, 65, 32)

        # Her token'ın her token'a "ne kadar baktığı": benzerlik skoru
        scores = (q @ k.transpose(-2, -1)) * self.scale  # (B, 6, 65, 65)
        # softmax SON eksende: her sorgu token'ı (satır) için ağırlıkların toplamı 1
        attn = scores.softmax(dim=-1)                   # (B, 6, 65, 65)
        if self.keep_attn:
            self.last_attn = attn.detach()
        attn = self.attn_drop(attn)

        out = attn @ v                                  # (B, 6, 65, 32): V'lerin ağırlıklı ortalaması
        out = out.transpose(1, 2).reshape(B, N, D)      # (B, 65, 192): 6 head'i yan yana birleştir (concat)
        return self.proj_drop(self.proj(out))           # (B, 65, 192)


# --------------------------------------------------------------------------------------
# 3) MLP ve Transformer block
# --------------------------------------------------------------------------------------
class MLP(nn.Module):
    """Her token'a AYRI AYRI uygulanan 2 katmanlı ağ: 192 -> 768 -> 192."""

    def __init__(self, dim=192, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):                               # (B, N, 192)
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))   # (B, N, 192)


class Block(nn.Module):
    """Pre-norm transformer block:
        x = x + Attention(LayerNorm(x))     <- token'lar arası bilgi alışverişi
        x = x + MLP(LayerNorm(x))           <- her token kendi içinde işlenir
    Residual (x + ...) sayesinde gradyan derin ağda kaybolmadan akar.
    """

    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop=0.0, attn_drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads, attn_drop, drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio, drop)

    def forward(self, x):                               # (B, N, dim)
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x                                        # (B, N, dim) — şekil değişmez


# --------------------------------------------------------------------------------------
# 4) Positional embedding seçenekleri
# --------------------------------------------------------------------------------------
def sincos_2d(grid, dim):
    """Sabit (öğrenilmeyen) 2B sinüs/kosinüs konum kodlaması. Çıktı: (grid*grid, dim).
    Boyutların yarısı satır konumunu, yarısı sütun konumunu kodlar; her yarıda farklı frekanslarda
    sin ve cos kullanılır (Vaswani et al. 2017'deki fikrin 2B hali)."""
    assert dim % 4 == 0, "sinusoidal için dim 4'e bölünmeli"
    n = dim // 4
    omega = 1.0 / (10000 ** (torch.arange(n, dtype=torch.float32) / n))   # (n,) frekanslar
    ys, xs = torch.meshgrid(torch.arange(grid, dtype=torch.float32),
                            torch.arange(grid, dtype=torch.float32), indexing="ij")
    y = ys.reshape(-1, 1) * omega                       # (grid², n)
    x = xs.reshape(-1, 1) * omega                       # (grid², n)
    return torch.cat([y.sin(), y.cos(), x.sin(), x.cos()], dim=1)   # (grid², dim)


# --------------------------------------------------------------------------------------
# 5) Vision Transformer
# --------------------------------------------------------------------------------------
class ViT(nn.Module):
    def __init__(self, img_size=32, patch_size=4, num_classes=10, dim=192, depth=8, num_heads=6,
                 mlp_ratio=4.0, pos_emb="learned", drop=0.0, attn_drop=0.0):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, 3, dim)
        n = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))   # öğrenilen "özet" token'ı

        self.pos_type = pos_emb
        if pos_emb == "learned":
            self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, dim))          # öğrenilir
        elif pos_emb == "sinusoidal":
            pe = torch.cat([torch.zeros(1, dim), sincos_2d(self.patch_embed.grid, dim)])  # CLS'e konum yok (0)
            self.register_buffer("pos_embed", pe.unsqueeze(0))                # sabit, öğrenilmez
        elif pos_emb == "none":
            self.pos_embed = None                                              # konum bilgisi hiç yok
        else:
            raise ValueError(f"bilinmeyen pos_emb: {pos_emb}")

        self.blocks = nn.ModuleList([Block(dim, num_heads, mlp_ratio, drop, attn_drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        # ViT/DeiT'teki standart başlatma: küçük std'li truncated normal, bias=0, LayerNorm=(1,0)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        if self.pos_type == "learned":
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward_features(self, x, verbose=False):
        def show(name, t):
            if verbose:
                print(f"  {name:28s} {tuple(t.shape)}")

        show("girdi", x)
        x = self.patch_embed(x)                                   # (B, 64, 192)
        show("patch embedding", x)
        cls = self.cls_token.expand(x.shape[0], -1, -1)           # (B, 1, 192)
        x = torch.cat([cls, x], dim=1)                            # (B, 65, 192)
        show("+ CLS token", x)
        if self.pos_embed is not None:
            x = x + self.pos_embed                                # (B, 65, 192)
        show(f"+ pos. emb. ({self.pos_type})", x)
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            show(f"block {i + 1}", x)
        x = self.norm(x)
        return x                                                  # (B, 65, 192)

    def forward(self, x, verbose=False):
        x = self.forward_features(x, verbose)
        cls_out = x[:, 0]                                         # (B, 192): sadece CLS token
        logits = self.head(cls_out)                               # (B, 10)
        if verbose:
            print(f"  {'CLS çıktısı':28s} {tuple(cls_out.shape)}")
            print(f"  {'head (logits)':28s} {tuple(logits.shape)}")
        return logits

    def keep_attention(self, on=True):
        """Attention rollout / görselleştirme için tüm katmanlarda attention haritalarını sakla."""
        for blk in self.blocks:
            blk.attn.keep_attn = on
            blk.attn.last_attn = None

    def attention_maps(self):
        """Son forward'dan: depth adet (B, heads, N, N) tensör listesi."""
        return [blk.attn.last_attn for blk in self.blocks]


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
