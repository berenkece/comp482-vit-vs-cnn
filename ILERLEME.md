# COMP482 Project 2 — T5: ViT vs. CNN (CIFAR-10)

**Durum:** 12 Aralık 2026 · **Teslim:** 20 Aralık 2026 23:59 (`COMP482_P2_T5_Kece_Sahin.zip`) · **Sözlü:** 21–25 Aralık

**Hipotez:** Eğitilmiş bir ResNet-18 öğretmenden knowledge distillation, sıfırdan eğitilen ViT'i iyileştirir; kazanç en çok %10 veride görülür.

**Şu anki cevap:** ResNet her veri miktarında ViT'ten 11–17 puan önde. Distillation kazancı seed gürültüsünün içinde kalıyor, yani hipotez şu an **desteklenmiyor**.

---

## Yapılanlar

### A. Altyapı
- [x] Ortam: RTX 3060 Laptop (6 GB), Python 3.14 `.venv`, PyTorch 2.14 + CUDA 13
- [x] Veri bölme (`scripts/make_splits.py` → `splits.npz`): 45k train / 5k validation / 10k test. %10, %25 ve %50 alt kümeleri sınıf dengeli ve iç içe (seed 0). Normalizasyon sadece train istatistikleriyle.
- [x] GPU'da duran veri yükleyici (`src/data.py`): random crop + flip; güçlü modda RandAugment + Mixup/CutMix
- [x] Augmentation örnekleri: `runs/aug_examples.png`

### B. Modeller (elle yazıldı, hazır transformer/ResNet kullanılmadı)
- [x] ViT (`src/vit.py`): 4×4 patch, 64 token + CLS, 8 blok, 6 head, boyut 192, **3,58M parametre**. Patch, pos-emb (learned / sin-cos / yok), depth ve heads ayarlanabilir.
- [x] ResNet-18 CIFAR varyantı (`src/resnet.py`): genişlik 36, **3,54M parametre**
- [x] Doğrulama testleri (`scripts/check_vit.py`, `check_resnet.py`):
  - Patch embedding = Conv2d (fark 0)
  - Elle yazılan attention = PyTorch'un hazır fonksiyonu (fark 1e-7)
  - 64 görüntüyle overfit testi geçti

### C. Eğitim
- [x] Eğitim döngüsü (`src/train.py`): AdamW, warmup + cosine, fp16, 50 epoch, batch 128
- [x] Checkpoint ve resume; resume sonrası sonuç birebir aynı (test edildi)
- [x] Hard distillation: 0,5·CE(gerçek etiket) + 0,5·CE(öğretmen tahmini)
- [x] Koşu yöneticisi (`scripts/run_all.py --group A|B`, `--status`)

### D. Koşular
- [x] **Grup A, 24 koşu:** ana karşılaştırma, veri verimliliği, distillation (12 Ara, ~2,5 saat)

### E. Analiz araçları
- [x] Test değerlendirmesi (`scripts/evaluate_test.py`) yazıldı, henüz **çalıştırılmadı**
- [x] Tablo ve grafik üretici (`scripts/make_results.py`): öğrenme eğrileri, veri verimliliği, distillation kazancı, ablation, augmentation
- [x] Kendi fotoğraflarla tahmin (`scripts/predict.py --folder <klasör>`)

---

## Grup A sonuçları (validation)

| Veri | ResNet-18 | ViT | ViT + distill | Fark (ResNet − ViT) |
|---|---|---|---|---|
| %10 (3 seed) | 67,3 ± 0,5 | 53,0 ± 1,0 | 53,8 ± 1,1 | 14,4 |
| %25 (1 seed) | 79,6 | 62,3 | 62,8 | 17,2 |
| %50 (1 seed) | 86,0 | 72,3 | 71,9 | 13,7 |
| %100 (3 seed) | 91,1 ± 0,1 | 80,1 ± 0,5 | 80,6 ± 0,8 | 11,0 |

**Distillation kazancı** (distill − aynı seed'deki ViT):
- %10: +0,9 ± 2,1 (seed'ler: +0,5 / +3,1 / −0,9)
- %25: +0,5
- %50: −0,4
- %100: +0,5 ± 1,2 (seed'ler: −0,4 / +0,1 / +1,9)

**Kazancın neden çıkmadığına dair adaylar:**
1. %10 veride öğretmen zayıf: %67 doğruluk, yani etiketlerin üçte biri yanlış.
2. Hard distillation sadece öğretmenin argmax tahminini aktarıyor, olasılık bilgisini atıyor.
3. Öğretmen train setini ezberlediyse, ViT'e gerçek etiketten farklı bir şey söylemiyor. Bu, öğretmenin train doğruluğu ölçülerek kontrol edilecek.

Kendi fotoğraflarla deneme (9 resim): gerçek nesnelerin hepsini ResNet doğru bildi. ViT ise bir atı kuş sandı.

---

## Yapılacaklar

### Koşular
- [ ] **Grup B, 11 koşu (~2 saat), 13 Aralık:** `.\.venv\Scripts\python.exe scripts\run_all.py --group B`
  - Ablation: patch 8, pos-emb sin-cos / yok, depth 4 / 12, heads 3 / 12
  - Augmentation: yok / güçlü (ViT ve ResNet)
- [ ] **F.** DeiT-Tiny fine-tune (ImageNet'te önceden eğitilmiş, en son)

### Analiz
- [ ] Distillation teşhisi: öğretmenin train doğruluğu
- [ ] E3: parametre, FLOPs, eğitim ve çıkarım süresi (GPU belirtilerek)
- [ ] E4: attention rollout (doğru ve yanlış tahminler)
- [ ] E5: Grad-CAM (ResNet)
- [ ] E6: robustness, patch-shuffle ve occlusion (ek deneyimiz)
- [ ] E7: en az 8 hata örneği, kategorilere ayrılmış
- [ ] E8: positional embedding benzerlik haritası
- [ ] E10: augmentation sonuçlarının inductive bias üzerinden yorumu
- [ ] Notebook: setup hücresi ve blok blok tensör boyutları

### Final (en sonda, bir kez)
- [ ] `scripts/evaluate_test.py`: test seti değerlendirmesi
- [ ] `scripts/make_results.py --split test`: final tablolar ve grafikler
- [ ] `distill_gain` grafiğinde etiketlerin hata çubuklarıyla çakışmasını düzelt

### Teslim
- [ ] IEEE rapor, 6–8 sayfa: en az 5 makale, kendi model diyagramımız, katkı ve AI kullanım beyanı
- [ ] Slaytlar (PDF)
- [ ] Notebook PDF'leri (çıktılarıyla)
- [ ] Model ağırlıkları için Drive linki
- [ ] ZIP: `COMP482_P2_T5_Kece_Sahin.zip`
- [ ] GitHub reposuna push
- [ ] Sözlü sınav hazırlığı: `vit.py` ve `train.py` satır satır

## Önerilen takvim

| Gün | İş |
|---|---|
| 13 Ara | Grup B koşuları; bu sırada E3–E8 analiz kodları |
| 14–15 Ara | Analizleri çalıştır, DeiT-Tiny, test değerlendirmesi |
| 16–18 Ara | Rapor ve slaytlar |
| 19 Ara | Notebook PDF'leri, Drive, ZIP, GitHub |
| 20 Ara | Yedek gün, teslim |
