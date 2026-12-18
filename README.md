# Sıfırdan Sinir Ağı — MNIST

NumPy dışında hiçbir ML kütüphanesi kullanmadan yazılmış, MNIST el yazısı
rakamlarını %98+ doğrulukla sınıflandıran çok katmanlı bir sinir ağı.
İleri yayılım, geri yayılım (backpropagation) ve mini-batch SGD'nin tamamı
elle yazılmıştır — eğitim amacıyla, her satırın ne yaptığını görebilmek için.

## Mimari

```
784 (28x28 piksel) -> 128 -> 64 -> 10 (softmax)
```

- **Gizli katmanlar:** `tanh` aktivasyonu
- **Çıkış katmanı:** doğrusal logitler + softmax (aktivasyon yok, kayıp doymasın diye)
- **Kayıp:** cross-entropy; softmax ile birleşince gradyan `p - y` olur
- **Optimizasyon:** mini-batch SGD + momentum (0.9)
- **Başlangıç:** He init

## Dosyalar

| Dosya | İçerik |
|---|---|
| `network.py` | `Dense`, `Tanh`, `softmax` ve `Network` — tüm ileri/geri yayılım matematiği |
| `mnist.py` | IDX formatından veri yükleme, indirme, [0,1] ölçekleme, one-hot etiketleme |
| `train.py` | Eğitim döngüsü, doğrulama ve test raporlama |

## Çalıştırma

```bash
pip install numpy
python train.py                     # varsayılan: 15 epok, lr 0.05, batch 64
python train.py --epochs 30 --lr 0.03 --hidden 256 128
```

Veri seti ilk çalıştırmada otomatik indirilir (`data/` klasörüne).

## Örnek çıktı

```
Epok  1/15  kayip 0.0554  dogrulama dogrulugu 0.9638  <- en iyi
...
Epok 15/15  kayip 0.0014  dogrulama dogrulugu 0.9838  <- en iyi

En iyi dogrulama: 0.9838 (epok 15)
Test dogrulugu: 0.9811 (98.11%)
```

## Doğrulama

Backprop'un doğru yazıldığından emin olmak için sayısal gradyan kontrolü
yapılmıştır: her parametre için analitik gradyan, merkezi sonlu farklarla
`(L(w+ε) - L(w-ε)) / 2ε` karşılaştırılmış; maksimum hata ~1e-10 çıkmıştır.

## Nasıl öğreniyor? (kısa özet)

1. **İleri yayılım:** her katmanda `y = Wx + b` ve aktivasyon uygulanır.
2. **Kayıp:** modelin olasılık dağılımı `p` ile gerçek etiket `y` arasındaki
   cross-entropy hesaplanır.
3. **Geri yayılım:** zincir kuralıyla kaybın her parametreye göre türevi
   (`dL/dW`, `dL/db`) çıkıştan girişe doğru taşınır.
4. **Güncelleme:** her parametre, gradyanının tersi yönde küçük bir adımla
   (`lr`) güncellenir; momentum önceki adımları hatırlayarak hızlandırır.
   Bu döngü binlerce kez tekrarlandığında ağ rakamları ayırt etmeyi öğrenir.
