[English](README.md) | Türkçe

# Gram Altın Ertesi Gün Fiyat Tahmini

Gram altının bir sonraki işlem gününün kapanış fiyatını Türk lirası cinsinden tahmin eden küçük bir doğrusal regresyon projesi. Regresyon NumPy ile sıfırdan yazıldı (normal denklem, pseudo-inverse ile çözülüyor) ve özellikler elle standartlaştırılıyor; yani hiçbir makine öğrenmesi kütüphanesi kullanılmıyor.

## Veri

`DataSet/gram_gold_10yrs.csv`, her gün için tarih, açılış ve kapanış fiyatı içeren noktalı virgülle ayrılmış bir dosya: 29 Mart 2021 ile 27 Mart 2026 arasında 1.445 satır. Tarihlerde Türkçe ay adları, fiyatlarda binlik ayracı olarak nokta (`1.021.04`) kullanılıyor; `Model/functions.py` veri kullanılmadan önce ikisini de dönüştürür.

## Nasıl çalışıyor

1. Tarihleri ve fiyatları ayrıştır, tarihe göre sırala, boşlukları bir önceki günün değeriyle doldur.
2. Hedef, ertesi günün kapanış fiyatı. Özellikler, bugünün açılış ve kapanış fiyatı (standartlaştırılmış).
3. Satırların zaman sırasındaki ilk %80'i modeli eğitir, son %20'si test eder.
4. Henüz ertesi gün fiyatı olmayan son satır, tahmini yapmak için kullanılır.

## Çalıştırma

```bash
pip install pandas numpy
python predict.py
```

Eğitim ve test boyutlarını, test satırlarındaki ortalama kare hatayı ve R²'yi, bir de tahmin edilen bir sonraki kapanış fiyatını yazdırır.

## Sonuçlar ve nasıl okunmalı

Son 214 satırda model yaklaşık 11.254 ortalama kare hata ve 0,989 R² veriyor. Bu güçlü görünüyor ama büyük ölçüde fiyat seviyesinin kendisinden geliyor: gram altın bu yıllarda sert yükseldi ve yarının kapanışı hep bugününkine yakın. "Yarının kapanışı bugünün kapanışına eşit" diyen basit bir referans, aynı satırlarda yaklaşık 11.194 ortalama kare hata alıyor, yani modelden biraz daha iyi. Dolayısıyla model fiyat seviyesini öğrenmiş, fiyatın bundan sonra nereye gideceği hakkında ek bir sinyal taşımıyor ve alım satım için kullanılmamalı.

## Bilinen sorunlar

- `Model/functions.py` içindeki `sayi_duzelt`, yalnızca metinde birden fazla nokta olduğunda değer döndürüyor; bu yüzden tek ondalık noktası olan 1.000 TL altındaki fiyatlar boş geliyor. Bu, Mart 2021'den Haziran 2022 başına kadar uzanan en eski satırları etkiliyor ve onlar eğitimden düşüyor. Model fiilen dosyadaki 1.445 satır yerine 1.070 kullanılabilir satırla çalışıyor: 856 eğitim, 214 test. Fonksiyon düzeltilirse bu satırlar geri gelir.
- Standartlaştırma, test satırları dahil tüm satırların ortalama ve standart sapmasını kullanıyor.
- Girdi olarak yalnızca açılış ve kapanış fiyatı olunca, bir regresyonun mevcut seviyenin ötesinde bulabileceği pek bir şey yok. Gecikmeli getiriler, oynaklık ya da döviz kuru denenecek sonraki şeyler olurdu.

## İletişim

Begüm Çetin · begumcetin22@gmail.com · [GitHub](https://github.com/beguumcetin)
