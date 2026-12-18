# Sonuçlar (test accuracy, %)

## Ana karşılaştırma ve data efficiency

| Veri | ViT | ResNet | ViT + hard distill. | ViT + soft distill. |
|---|---|---|---|---|
| 10% | 53.10 ± 0.31 (n=3) | 68.21 ± 0.37 (n=3) | 54.02 ± 0.48 (n=3) | 57.40 ± 0.98 (n=3) |
| 25% | 62.94 (n=1) | 80.41 (n=1) | 62.77 (n=1) | — |
| 50% | 73.13 (n=1) | 86.40 (n=1) | 72.77 (n=1) | — |
| 100% | 80.55 ± 0.29 (n=3) | 90.83 ± 0.37 (n=3) | 80.57 ± 0.32 (n=3) | 82.15 ± 0.20 (n=3) |

## Distillation kazancı (pp, ViT'e göre, aynı seed eşleştirmesiyle)

| Veri | ViT + hard distill. | ViT + soft distill. |
|---|---|---|
| 10% | +0.92 ± 0.57 (n=3) | +4.30 ± 0.85 (n=3) |
| 25% | -0.17 (n=1) | — |
| 50% | -0.36 (n=1) | — |
| 100% | +0.01 ± 0.17 (n=3) | +1.60 ± 0.36 (n=3) |

## ViT ablation'ları (100% veri, seed 0)

| Varyant | Accuracy | Fark |
|---|---|---|
| baseline (p4, d8, h6, learned) | 80.33 | +0.00 |
| depth 12 | 80.88 | +0.55 |
| depth 4 | 79.71 | -0.62 |
| heads 12 | 79.98 | -0.35 |
| heads 3 | 79.66 | -0.67 |
| patch 8 | 74.40 | -5.93 |
| pos. emb.: none | 72.88 | -7.45 |
| pos. emb.: sinusoidal | 78.45 | -1.88 |

## Augmentation (100% veri, seed 0)

| Model | none | standard | strong |
|---|---|---|---|
| ViT | 74.87 | 80.33 | 77.96 |
| ResNet | 80.06 | 91.02 | 90.67 |

## Bütün koşular

Eğitim süreleri sadece aynı GPU'daki koşular arasında karşılaştırılabilir.

| Klasör | Koşu | Accuracy | Parametre | Eğitim süresi (dk) | GPU |
|---|---|---|---|---|---|
| runs | distill_f10_s0 | 53.49 | 3.58M | 1.4 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | distill_f10_s1 | 54.14 | 3.58M | 1.4 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | distill_f10_s2 | 54.43 | 3.58M | 1.4 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | distill_f25_s0 | 62.77 | 3.58M | 3.5 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | distill_f50_s0 | 72.77 | 3.58M | 6.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | distill_full_s0 | 80.44 | 3.58M | 13.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | distill_full_s1 | 80.93 | 3.58M | 14.1 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | distill_full_s2 | 80.33 | 3.58M | 14.0 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | resnet_f10_s0 | 67.83 | 3.54M | 0.8 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | resnet_f10_s1 | 68.57 | 3.54M | 0.8 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | resnet_f10_s2 | 68.24 | 3.54M | 0.8 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | resnet_f25_s0 | 80.41 | 3.54M | 1.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | resnet_f50_s0 | 86.40 | 3.54M | 3.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | resnet_full_s0 | 90.81 | 3.54M | 8.1 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | resnet_full_s1 | 91.21 | 3.54M | 7.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | resnet_full_s2 | 90.47 | 3.54M | 7.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | soft_f10_s0 | 58.49 | 3.58M | 1.6 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | soft_f10_s1 | 56.57 | 3.58M | 1.6 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | soft_f10_s2 | 57.15 | 3.58M | 1.6 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | soft_full_s0 | 81.92 | 3.58M | 15.7 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | soft_full_s1 | 82.30 | 3.58M | 15.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | soft_full_s2 | 82.24 | 3.58M | 15.0 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | vit_f10_s0 | 53.21 | 3.58M | 1.2 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | vit_f10_s1 | 52.75 | 3.58M | 1.2 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | vit_f10_s2 | 53.34 | 3.58M | 1.2 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | vit_f25_s0 | 62.94 | 3.58M | 2.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | vit_f50_s0 | 73.13 | 3.58M | 5.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | vit_full_s0 | 80.62 | 3.58M | 12.0 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | vit_full_s1 | 80.80 | 3.58M | 11.9 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs | vit_full_s2 | 80.24 | 3.58M | 11.8 | NVIDIA GeForce RTX 3060 Laptop GPU |
| runs_colab | resnet_augnone_s0 | 80.06 | 3.54M | 9.2 | Tesla T4 |
| runs_colab | resnet_augstrong_s0 | 90.67 | 3.54M | 11.1 | Tesla T4 |
| runs_colab | resnet_full_s0 | 91.02 | 3.54M | 9.6 | Tesla T4 |
| runs_colab | vit_augnone_s0 | 74.87 | 3.58M | 15.3 | Tesla T4 |
| runs_colab | vit_augstrong_s0 | 77.96 | 3.58M | 17.0 | Tesla T4 |
| runs_colab | vit_depth12_s0 | 80.88 | 5.36M | 23.2 | Tesla T4 |
| runs_colab | vit_depth4_s0 | 79.71 | 1.80M | 8.0 | Tesla T4 |
| runs_colab | vit_full_s0 | 80.33 | 3.58M | 15.2 | Tesla T4 |
| runs_colab | vit_heads12_s0 | 79.98 | 3.58M | 18.6 | Tesla T4 |
| runs_colab | vit_heads3_s0 | 79.66 | 3.58M | 13.8 | Tesla T4 |
| runs_colab | vit_patch8_s0 | 74.40 | 3.60M | 9.9 | Tesla T4 |
| runs_colab | vit_posnone_s0 | 72.88 | 3.57M | 15.5 | Tesla T4 |
| runs_colab | vit_possin_s0 | 78.45 | 3.57M | 15.6 | Tesla T4 |
