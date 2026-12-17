# COMP482 Project 2 — T5: Vision Transformer vs. CNN (CIFAR-10)

MEF University, Fall 2026 · Zeyneb Beren Keçe, Efe Murathan Şahin
**Teslim:** 20 Aralık 2026 23:59 · dosya adı `COMP482_P2_T5_Kece_Sahin.zip` · **Sözlü:** 21–25 Aralık

> **Devir notu (17 Aralık, Efe → Beren).** Bütün eğitimler bitti (43 koşu). Kalan iş: birkaç analiz, DeiT-Tiny,
> test değerlendirmesi, notebook, rapor, slaytlar ve teslim. Bu dosya projeye hiç bakmadan devam edebilmen için
> yazıldı: ne yapıldı, ne çıktı, ne beklenmişti, ne kaldı ve nasıl yapılır. Sayıların hepsi **validation** setinden;
> test setine henüz hiç bakılmadı.

---

## 1. Bir paragrafta sonuç

Aynı boyutta (~3,5M parametre) ve sıfırdan eğitilen ResNet-18, CIFAR-10'da ViT'i her veri miktarında 11–17 puan
geçiyor. Hipotezimiz (ResNet öğretmenden distillation ViT'i iyileştirir, en çok %10 veride) **DeiT tarzı hard
distillation ile tutmadı** (kazanç seed gürültüsü içinde, +0,5 / +0,9 puan). Nedenini araştırmak için **soft
distillation** (Hinton) denedik: aynı öğretmenle kazanç **%10'da +5,1, %100'de +2,5 puan**, 6 eşleşmenin 6'sında
pozitif. Yani hipotez soft distillation ile destekleniyor ve öğretmenden aktarılan bilginin **biçimi** (argmax mı,
olasılık dağılımı mı) belirleyici çıktı.

---

## 2. Ne öngörmüştük, ne çıktı

| Öngörü (proposal / literatür) | Sonuç | Not |
|---|---|---|
| Eşit boyutta, sıfırdan eğitimde CNN > ViT | ✅ Tuttu | Her oranda 11–17 puan fark |
| Veri azaldıkça ViT daha çok zorlanır | ✅ Büyük ölçüde | Fark %100'de 11, %10'da 14; en büyük fark %25'te 17 ama orası tek seed |
| **Hard** distillation ViT'i iyileştirir, en çok %10'da | ❌ Tutmadı | +0,9 ± 2,1 (%10), +0,5 ± 1,2 (%100) |
| **Soft** distillation (sonradan eklendi) | ✅ Tuttu | +5,1 ± 2,0 (%10) > +2,5 ± 0,9 (%100) |
| Güçlü augmentation ViT'e yardım eder (DeiT) | ❌ 50 epoch'ta tersine | ViT 80,1 → 76,8. Val loss 49. epoch'ta hâlâ düşüyor: model yetişmemiş, daha uzun eğitim gerekir |
| Positional embedding önemli | ✅ Tuttu | Pos-emb yok: −7,2 puan. Sin-cos, learned'e yakın (−1,2) |
| Büyük patch (8×8) kötüleştirir | ✅ Tuttu | −6,0 puan (64 yerine 16 token) |
| Depth / head sayısı | Küçük etki | Hepsi ±0,8 puan içinde; depth 4 yarı parametreyle sadece −0,4 |
| ViT patch karıştırmaya daha dayanıklı (Naseer ve ark. 2021) | ✅ Tuttu | k=8'de ViT %47,6, ResNet %23,5 |
| Farklı GPU'da aynı sonuç | ✅ Yakın | Colab T4 vs RTX 3060: ViT 80,06 / 80,30, ResNet 91,68 / 90,98 |

Hard distillation'ın neden tutmadığına dair adaylar:
1. %10 veride öğretmen zayıf (%67): argmax etiketlerinin üçte biri yanlış.
2. Hard distillation öğretmenin sadece argmax'ını aktarıyor, olasılık bilgisini atıyor. **Grup C bunu destekliyor:** aynı öğretmen olasılıklarıyla aktarılınca kazanç çıkıyor.
3. Öğretmen train setini ezberliyor (train doğruluğu %99,5). Train görüntülerinde argmax'ı gerçek etiketle neredeyse aynı, yani yeni bilgi taşımıyor.
4. DeiT 300 epoch + ImageNet; biz 50 epoch + CIFAR-10 (4,5k–45k görüntü).

---

## 3. Klasör yapısı

```
src/            vit.py (elle yazılmış ViT), resnet.py, data.py (GPU'da duran loader), train.py (ortak eğitim), models.py
scripts/        run_all.py (bütün koşular), make_results.py (tablo + grafik), evaluate_test.py (test, bir kez),
                predict.py (kendi resimlerle tahmin), check_*.py (doğrulama testleri), make_splits.py
runs/           Grup A (24) + Grup C (6) — RTX 3060 Laptop. Her koşu: config.json, log.csv (epoch epoch), summary.json
runs_colab/     Grup B (11) + referans vit_full_s0 / resnet_full_s0 — Colab Tesla T4
figures/        aug_examples, Grad-CAM, robustness, patch-shuffle / occlusion örnekleri
results/val/    tables.md + learning_curves, data_efficiency, distill_gain, ablations, augmentation (png + pdf)
results/        robustness_results.json
docs/           proposal PDF'i
notebooks/      (teslim notebook'u buraya — henüz boş)
splits.npz      45k train / 5k val bölmesi + %10/%25/%50 alt kümeleri (herkes aynısını kullansın diye repoda)
```

**İki klasör kuralı:** `runs/` ve `runs_colab/` içinde aynı isimli iki koşu var (`vit_full_s0`, `resnet_full_s0`).
Scriptler ikisini ayrı tutar (`runs/...` / `runs_colab/...`). Grup A analizleri `runs/`'daki referansla, ablation ve
augmentation ise aynı GPU'da eğitilen `runs_colab/` referansıyla karşılaştırılır.

**Renk ve isim kuralı (bütün grafiklerde aynı):** ResNet = mavi `#1f77b4`, ViT = turuncu `#ff7f0e`,
hard distill = yeşil `#2ca02c`, soft distill = mor `#9467bd`. İsimler: "ResNet", "ViT", "ViT + hard distill.",
"ViT + soft distill.".

---

## 4. Kurulum ve çalıştırma

**Model ağırlıkları (`final.pt`) GitHub'da yok** (.gitignore). Analiz ve test için gerekli:
- `runs/` ağırlıkları (30 dosya): Efe **`comp482_runs_weights.zip`** (430 MB) olarak gönderdi. Repo klasöründe
  (`comp482-vit-vs-cnn/`) aç; içindeki yollar `runs/<koşu>/final.pt` olduğu için dosyalar kendiliğinden yerine oturur.
- `runs_colab/` ağırlıkları: Beren'in Drive'ında (`comp482_runs`) → `runs_colab/<koşu>/final.pt` olarak koy.

Teslimde ağırlıklar için **Drive linki** isteniyor: zip'i de Drive'a yükleyip `comp482_runs` ile aynı yere koyarsan
tek link ikisini de kapsar.

```bash
pip install -r requirements.txt          # Colab'da torch hazır; timm DeiT için
python scripts/run_all.py --status       # koşuların durumu (runs/ için; Colab için --out ver)
python scripts/make_results.py           # results/val/ altına tablolar + grafikler (sadece CPU, saniyeler)
python scripts/predict.py --folder resimlerim   # iki modelle kendi resimlerinde tahmin
```

Colab'da: `drive.mount` → repoyu clone → `%cd comp482-vit-vs-cnn` → aynı komutlar. CIFAR-10 yoksa kod kendi indirir.

---

## 5. Deney düzeni

Bütün koşular aynı tarifle: AdamW (lr 1e-3, wd 0,05), 5 epoch warmup + cosine, batch 128, **50 epoch**, fp16,
grad clip 1,0, son epoch'taki model (model seçimi yok). Standart augmentation: random crop (pad 4) + yatay çevirme.
Seed'ler: %10 ve %100'de 3 seed, %25 ve %50'de 1 seed.

| Grup | Ne | Nerede | Koşu |
|---|---|---|---|
| A | ResNet / ViT / hard distill × %10, 25, 50, 100 | RTX 3060 | 24 |
| B | 7 ViT ablation + augmentation (yok / güçlü) × 2 model + 2 referans | Colab T4 | 13 |
| C | Soft distill (T = 4, α = 0,5) × %10, %100, 3 seed | RTX 3060 | 6 |

Modeller: ViT 4×4 patch, 64 token + CLS, 8 blok, 6 head, boyut 192, **3,58M**. ResNet-18 CIFAR varyantı (3×3 stem,
max-pool yok), genişlik 36, **3,54M**. Hiçbiri hazır kütüphane bloğu kullanmıyor; elle yazılan patch embedding
Conv2d ile, attention PyTorch'un `scaled_dot_product_attention`'ı ile birebir aynı sonucu veriyor (`check_vit.py`).

Distillation kaybı:
- Hard (DeiT): `0,5·CE(y) + 0,5·CE(argmax öğretmen)`
- Soft (Hinton): `0,5·CE(y) + 0,5·T²·KL(softmax(öğretmen/T) ‖ softmax(öğrenci/T))`, T = 4

Öğretmen her zaman **aynı oran ve aynı seed'le** eğitilmiş ResNet; kazanç aynı seed'deki ViT'e göre ölçülüyor.

---

## 6. Sonuçlar (validation, %)

### Ana karşılaştırma, veri verimliliği, distillation

| Veri | ResNet | ViT | ViT + hard | ViT + soft |
|---|---|---|---|---|
| %10 (3 seed) | 67,3 ± 0,5 | 53,0 ± 1,0 | 53,8 ± 1,1 | **58,0 ± 2,3** |
| %25 (1 seed) | 79,6 | 62,3 | 62,8 | — |
| %50 (1 seed) | 86,0 | 72,3 | 71,9 | — |
| %100 (3 seed) | 91,1 ± 0,1 | 80,1 ± 0,5 | 80,6 ± 0,8 | **82,5 ± 0,7** |

Distillation kazancı (aynı seed'deki ViT'e göre): hard +0,9 ± 2,1 (%10), +0,5 (%25), −0,4 (%50), +0,5 ± 1,2 (%100);
soft **+5,1 ± 2,0** (%10: +7,4 / +4,3 / +3,5), **+2,5 ± 0,9** (%100: +1,5 / +2,8 / +3,2).

### Ablation (ViT, %100, seed 0, referans 80,1)

depth 12: 80,7 (+0,6) · heads 12: 80,4 (+0,3) · depth 4: 79,7 (−0,4) · heads 3: 79,3 (−0,8) ·
pos-emb sin-cos: 78,9 (−1,2) · **patch 8: 74,1 (−6,0)** · **pos-emb yok: 72,8 (−7,2)**

### Augmentation (%100, seed 0)

| | yok | standart | güçlü |
|---|---|---|---|
| ResNet | 79,7 | 91,7 | 91,5 |
| ViT | 73,4 | 80,1 | 76,8 |

### Robustness (Beren; validation; ResNet / ViT)

| Patch-shuffle k | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| ResNet | 91,7 | 60,2 | 30,7 | 23,5 |
| ViT | 80,0 | 51,8 | 46,7 | 47,6 |

| Occlusion kare boyutu | 0 | 8 | 12 | 16 |
|---|---|---|---|---|
| ResNet | 91,7 | 85,7 | 76,3 | 60,1 |
| ViT | 80,0 | 75,6 | 67,3 | 54,5 |

k = 8'de parçalar 4×4 piksel = ViT'in patch boyutu: ViT görüntüye bir "patch torbası" gibi bakıyor, ResNet yerel
yapıya bağlı. Occlusion'da ResNet mutlak olarak hâlâ önde ama düşüşü daha büyük (−31,6'ya karşı −25,5).

### Eğitim süreleri (aynı GPU içinde karşılaştır)
RTX 3060 (%100 veri): ResNet ~8 dk, ViT ~12 dk, hard distill ~14 dk, soft distill ~16 dk. Colab T4: ResNet ~9,6 dk,
ViT ~15,2 dk. Her koşunun süresi ve GPU adı `summary.json`'da.

---

## 7. Rapor için gözlemler

- **Overfitting** (`results/val/learning_curves.png`): %100'de ViT train %95,5 / val %80,1 (fark 15), ResNet fark 8.
  ViT'in val loss'u **31. epoch'ta** dibe vuruyor (0,62), sonra 0,77'ye çıkıyor; val doğruluğu düz kalıyor → yanlış
  tahminlerinde giderek daha emin oluyor. 3 seed'de de aynı epoch.
- Augmentation kapalıyken ikisi de train'i %100 ezberliyor; ViT val loss 0,85 → 2,15.
- Soft distillation overfitting'i azaltıyor: fark 15 → 12 puan, val loss dibi ~37. epoch'a kayıyor (öğretmen
  olasılıkları regularizer gibi). Hard distillation azaltmıyor.
- **Inductive bias (E10) için ana kanıtlar:** az veride büyük fark, augmentation'ı kapatınca ResNet'in 12, ViT'in 7
  puan düşmesi, pos-emb'siz ViT'in −7 puan, patch-shuffle'da ViT'in daha dayanıklı olması.
- Dikkat: %25 ve %50 tek seed; "%25'te en büyük fark" kesin değil. Soft distillation'da "%10'da daha büyük kazanç"
  n = 3 ile yön olarak güçlü, istatistiksel kesinliği sınırlı.
- Grup A ve B farklı GPU'larda koştu; doğruluk farkı seed oynaması kadar (≤ 0,7 puan), süreler karşılaştırılmamalı.

---

## 8. Yapılanlar

- [x] Veri bölme, GPU loader, augmentation (standart + RandAugment/Mixup/CutMix), örnek görsel
- [x] ViT ve ResNet elle; doğrulama testleri (Conv2d / SDPA eşitliği, overfit testi, resume testi)
- [x] Eğitim kodu: warmup + cosine, fp16, checkpoint/resume, hard ve soft distillation
- [x] Grup A (24), Grup B (13), Grup C (6) — 43 koşu, hepsi 50 epoch
- [x] E1/E2/E9: tablolar, veri verimliliği, distillation kazancı, öğrenme eğrileri, ablation ve augmentation grafikleri
- [x] E5 Grad-CAM (Beren), E6 robustness: patch-shuffle + occlusion (Beren)
- [x] Kendi fotoğraflarla tahmin aracı (`predict.py`)

## 9. Yapılacaklar ve nasıl

- [ ] **Ağırlıkları indir** (bölüm 4) — aşağıdakilerin çoğu bunlara bağlı.
- [ ] **Grad-CAM ve robustness kodunu repoya koy** (şu an sadece çıktıları var).
- [ ] **E3 maliyet:** parametre `summary.json`'da. FLOPs: `torch.utils.flop_counter.FlopCounterMode` ile 1×3×32×32
  girişte. Çıkarım süresi: **bütün modelleri aynı GPU'da** ölç (warmup + `torch.cuda.synchronize()`, batch 512).
- [ ] **E4 attention rollout (ViT):** `model.keep_attention(True)`; `model(x)`; `model.attention_maps()` → 8 katman,
  her biri (B, 6, 65, 65). Head ortalaması + birim matris, satır normalize, katmanlar boyunca çarp (Abnar & Zuidema
  2020); CLS satırının 64 patch'i → 8×8 → 32×32'ye büyüt. Doğru ve yanlış tahmin örnekleri; Grad-CAM ile yan yana
  koymak güzel olur. ViT + soft distill'in haritası da ilginç olabilir.
- [ ] **E8 positional embedding:** `model.pos_embed[0, 1:]` (64×192) → cosine similarity 64×64 → her patch için 8×8
  harita (ViT makalesindeki şekil). Learned (`runs/vit_full_s0`) ile sin-cos'u (`runs_colab/vit_possin_s0`) karşılaştır.
- [ ] **E1 test değerlendirmesi (bir kez, en sonda):** `python scripts/evaluate_test.py` → `results/test_results.csv`
  + `results/preds/<klasör>/<koşu>.npz`. Sonra `python scripts/make_results.py --split test` → `results/test/`.
  Rapordaki sayılar buradan.
- [ ] **E7 ≥ 8 hata örneği, kategorili:** `results/preds/...npz`'deki olasılıklardan (yanlış + yüksek güven). Kategori
  fikirleri: benzer sınıflar (kedi/köpek, otomobil/kamyon), arka plana bakma, düşük çözünürlük, alışılmadık açı.
  Beren'in `gradcam_failures_*.png`'leri de kullanılabilir.
- [ ] **F DeiT-Tiny:** `timm.create_model("deit_tiny_patch16_224", pretrained=True, num_classes=10)`, görüntüleri
  224'e büyüt, düşük lr (~5e-5–1e-4), birkaç epoch yeter. `train.py`'de yok, ayrı script gerekir. Raporda "adil
  kıyas değil, referans" diye sun (ImageNet ön eğitimi, 5,7M parametre).
- [ ] **E10 yorum:** bölüm 7'deki kanıtlar.
- [ ] **Notebook** (`notebooks/`): setup hücresi, veri bölmesi, blok blok tensör boyutları (`model(x, verbose=True)`
  hazır), sonuçların yüklenmesi ve bütün grafikler → çıktılarıyla PDF.
- [ ] **Rapor:** IEEE, 6–8 sayfa, ≥ 5 makale, kendi model diyagramımız, katkı beyanı. Kaynak önerileri: ViT
  (Dosovitskiy 2021), DeiT (Touvron 2021), ResNet (He 2016), Distillation (Hinton 2015), Attention rollout (Abnar &
  Zuidema 2020), Grad-CAM (Selvaraju 2017), Do ViTs see like CNNs (Raghu 2021), Intriguing Properties of ViTs
  (Naseer 2021), RandAugment (Cubuk 2020).
- [ ] **AI kullanımı ayrı dosya** (hoca raporun içinde değil, ayrı istedi) — bölüm 10.
- [ ] **Slaytlar** (PDF), **Drive linki** (ağırlıklar), **ZIP**, GitHub son push.
- [ ] Sözlü sınav hazırlığı: `src/vit.py` (patch embedding, attention, pos-emb) ve `src/train.py` (distillation kaybı).

---

## 10. AI kullanım politikası

- Hoca AI kullanımına olumlu bakıyor ("bu, AI'yı ne kadar iyi kullanabildiğinizin de testi olmalı").
- **AI kullanımı raporun içinde anlatılmayacak; ayrı bir dosya olarak teslim edilecek.**
- Efe'nin tarafı: kodun büyük kısmı (modeller, veri hattı, eğitim, koşu yöneticisi, sonuç/grafik scriptleri, soft
  distillation) **Claude Code (Anthropic)** ile, Efe'nin yönlendirmesiyle yazıldı. Deney tasarımı kararları (veri
  oranları, seed sayıları, hipotez, ResNet'i kendimiz yazmak, soft distillation'ı eklemek) Efe ile konuşularak
  verildi; koşular Efe'nin makinesinde çalıştırıldı. AI ayrıca hata ayıklamada kullanıldı (Windows'ta DataLoader
  çökmesi, Python 3.15 segfault'u, channels_last yüzünden yavaşlayan ResNet). Doğruluk AI'ya bırakılmadı: elle
  yazılan katmanlar PyTorch referanslarıyla karşılaştırıldı, overfit ve resume testleri yapıldı, test seti en sona
  saklandı.
- Beren'in tarafı (Grup B, Grad-CAM, robustness, rapor): Beren kendi kullanımını ekleyecek.

---

## 11. Teslim kontrol listesi

`COMP482_P2_T5_Kece_Sahin.zip` içinde: rapor PDF, AI kullanımı dosyası, slaytlar PDF, çıktılı notebook PDF, kod
(bu repo, `.pt` dosyaları hariç), ağırlıklar için Drive linki. Son tarih 20 Aralık 23:59.
