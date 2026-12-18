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
| `chat.py` | Aynı ağın niyet sınıflandırmasıyla çalışan sohbet botu (aşağıda) |
| `gpt.py` | Sıfırdan mini-GPT: karakter düzeyinde Transformer (aşağıda) |

## lbx2 Mini-GPT (Transformer)

GPT mimarisinin tamamı elle yazılmıştır: çoklu-baş nedensel dikkat
(multi-head self-attention), LayerNorm, ileri beslemeli bloklar, residual
bağlantılar ve Adam optimizasyonu — hepsi saf NumPy. Model, Türkçe
Wikipedia makalelerinden oluşan derlem üzerinde karakter düzeyinde
eğitilir ve metin üretir.

```bash
python gpt.py gradcheck                      # backprop doğrulaması
python gpt.py fetchdata                      # büyük derlemi indir (1.2M kelime)
python gpt.py train --steps 10000            # eğitim (~10 dk)
python gpt.py sample --prompt "istanbul"     # metin üretimi
```

Derlem: Türkçe Wikipedia'nın CirrusSearch dump'inden süzülmüş düz metin,
~9 milyon karakter / ~1.2 milyon kelime (559 makale). `train` komutu büyük
derlemi bulamazsa küçük derlemi indirip onunla eğitir.

Örnek üretim (10.000 adım, 1.2M kelime derlem):

```
türkiye bulunmaktatı. Bu dileri 012. senest düzene baydılması addatı.
1913 - Türkiye Karan Haille Milli dildi. 2016'da etmiştir. Encandırı,
sanatçısı ve yapıları damından sonucusu. Melinemas Herta, İstal
sırağından Edithleri alanlık güneş kendilerinin başar
```

Not: Bu, ~116 bin parametrelik bir eğitim modelidir — kelime biçimlerini ve
sık kalıpları öğrenir ama anlamlı cümleler kuramaz. Gerçek LLM'ler
milyarlarca parametre ve trilyonlarca token ile eğitilir.

## lbx2 Sohbet Botu

Aynı sıfırdan sinir ağı, bu kez **soru-cevap** için: kullanıcı cümlesi
bag-of-words vektörüne çevrilir, ağ bunu niyetlere (selamlama, isim,
teşekkür, espri...) sınıflandırır ve güven eşiği (0.5) altındaysa bot
durup "bunu bilmiyorum" der. Saat/tarih ve dört işlem soruları kurallarla
çözülür.

```bash
python chat.py          # etkileşimli sohbet
python chat.py --demo   # örnek sorularla otomatik test
```

Örnek:

```
Sen : merhaba
lbx2: Selam! Bir seyler sormaya hazirim.

Sen : 12 carpi 7 kac eder
lbx2: Sonuc: 12 * 7 = 84

Sen : adin ne
lbx2: Ben lbx2! Sifirdan yazilmis bir sinir agiyla calisan kucuk bir sohbet botuyum.
```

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
