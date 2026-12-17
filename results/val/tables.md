# Sonuçlar (val accuracy, %)

## Ana karşılaştırma ve data efficiency

| Veri | ViT | ResNet | ViT + hard distill. | ViT + soft distill. |
|---|---|---|---|---|
| 10% | 52.96 ± 1.00 (n=3) | 67.34 ± 0.54 (n=3) | 53.85 ± 1.08 (n=3) | 58.03 ± 2.33 (n=3) |
| 25% | 62.34 (n=1) | 79.58 (n=1) | 62.84 (n=1) | — |
| 50% | 72.26 (n=1) | 85.98 (n=1) | 71.88 (n=1) | — |
| 100% | 80.06 ± 0.47 (n=3) | 91.07 ± 0.08 (n=3) | 80.59 ± 0.78 (n=3) | 82.54 ± 0.72 (n=3) |

## Distillation kazancı (pp, ViT'e göre, aynı seed eşleştirmesiyle)

| Veri | ViT + hard distill. | ViT + soft distill. |
|---|---|---|
| 10% | +0.89 ± 2.07 (n=3) | +5.07 ± 2.05 (n=3) |
| 25% | +0.50 (n=1) | — |
| 50% | -0.38 (n=1) | — |
| 100% | +0.53 ± 1.22 (n=3) | +2.48 ± 0.90 (n=3) |

## ViT ablation'ları (100% veri, seed 0)

| Varyant | Accuracy | Fark |
|---|---|---|
| baseline (p4, d8, h6, learned) | 80.06 | +0.00 |
| depth 12 | 80.66 | +0.60 |
| depth 4 | 79.66 | -0.40 |
| heads 12 | 80.38 | +0.32 |
| heads 3 | 79.28 | -0.78 |
| patch 8 | 74.10 | -5.96 |
| pos. emb.: none | 72.82 | -7.24 |
| pos. emb.: sinusoidal | 78.86 | -1.20 |

## Augmentation (100% veri, seed 0)

| Model | none | standard | strong |
|---|---|---|---|
| ViT | 73.44 | 80.06 | 76.80 |
| ResNet | 79.68 | 91.68 | 91.52 |

## Bütün koşular

Eğitim süreleri sadece aynı GPU'daki koşular arasında karşılaştırılabilir.

| Klasör | Koşu | Accuracy | Parametre | Eğitim süresi (dk) | GPU |
|---|---|---|---|---|---|
| runs | distill_f10_s0 | 53.72 | 3.58M | 1.4 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | distill_f10_s1 | 54.98 | 3.58M | 1.4 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | distill_f10_s2 | 52.84 | 3.58M | 1.4 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | distill_f25_s0 | 62.84 | 3.58M | 3.5 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | distill_f50_s0 | 71.88 | 3.58M | 6.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | distill_full_s0 | 79.86 | 3.58M | 13.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | distill_full_s1 | 80.50 | 3.58M | 14.1 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | distill_full_s2 | 81.42 | 3.58M | 14.0 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | resnet_f10_s0 | 67.96 | 3.54M | 0.8 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | resnet_f10_s1 | 67.04 | 3.54M | 0.8 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | resnet_f10_s2 | 67.02 | 3.54M | 0.8 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | resnet_f25_s0 | 79.58 | 3.54M | 1.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | resnet_f50_s0 | 85.98 | 3.54M | 3.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | resnet_full_s0 | 90.98 | 3.54M | 8.1 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | resnet_full_s1 | 91.12 | 3.54M | 7.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | resnet_full_s2 | 91.10 | 3.54M | 7.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | soft_f10_s0 | 60.64 | 3.58M | 1.6 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | soft_f10_s1 | 56.18 | 3.58M | 1.6 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | soft_f10_s2 | 57.26 | 3.58M | 1.6 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | soft_full_s0 | 81.76 | 3.58M | 15.7 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | soft_full_s1 | 83.18 | 3.58M | 15.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | soft_full_s2 | 82.68 | 3.58M | 15.0 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | vit_f10_s0 | 53.26 | 3.58M | 1.2 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | vit_f10_s1 | 51.84 | 3.58M | 1.2 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | vit_f10_s2 | 53.78 | 3.58M | 1.2 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | vit_f25_s0 | 62.34 | 3.58M | 2.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | vit_f50_s0 | 72.26 | 3.58M | 5.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | vit_full_s0 | 80.30 | 3.58M | 12.0 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | vit_full_s1 | 80.36 | 3.58M | 11.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | vit_full_s2 | 79.52 | 3.58M | 11.8 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs_colab | resnet_augnone_s0 | 79.68 | 3.54M | 9.2 | Tesla T4 |
| runs_colab | resnet_augstrong_s0 | 91.52 | 3.54M | 11.1 | Tesla T4 |
| runs_colab | resnet_full_s0 | 91.68 | 3.54M | 9.6 | Tesla T4 |
| runs_colab | vit_augnone_s0 | 73.44 | 3.58M | 15.3 | Tesla T4 |
| runs_colab | vit_augstrong_s0 | 76.80 | 3.58M | 17.0 | Tesla T4 |
| runs_colab | vit_depth12_s0 | 80.66 | 5.36M | 23.2 | Tesla T4 |
| runs_colab | vit_depth4_s0 | 79.66 | 1.80M | 8.0 | Tesla T4 |
| runs_colab | vit_full_s0 | 80.06 | 3.58M | 15.2 | Tesla T4 |
| runs_colab | vit_heads12_s0 | 80.38 | 3.58M | 18.6 | Tesla T4 |
| runs_colab | vit_heads3_s0 | 79.28 | 3.58M | 13.8 | Tesla T4 |
| runs_colab | vit_patch8_s0 | 74.10 | 3.60M | 9.9 | Tesla T4 |
| runs_colab | vit_posnone_s0 | 72.82 | 3.57M | 15.5 | Tesla T4 |
| runs_colab | vit_possin_s0 | 78.86 | 3.57M | 15.6 | Tesla T4 |
