# Düzlemde parça ölçümü

Özel çoklu nesne regresyonu. girdi/ klasöründe 120 adet 640 × 480 PNG sahne, hedef/ klasöründe aynı köke sahip UTF-8 JSON dosyaları bulunur. Sayısal dosya numarasının 4 ile bölümünden kalan k, referans/a4-k.png ve referans/masa-k.png çiftini belirler. Referanslar sahne değildir. Test yazılımı gerçek hedefleri yalnızca tahminden sonra okur.

Her hedefte ref düzenek numarası, group senaryo türü ve parts parça listesi vardır. center görüntüde x,y piksel koordinatları, kind şekil, dims milimetre cinsinden dış çap veya uzun ve kısa kenar, hole iç çap ya da null değeridir. Boş sahnede parça listesi boştur. Görüntüye girilen perspektif dönüşümünden önce ölçüler belirlenir. Hedefler modelin çıktısından türetilmez. Her grupta 12 sahne vardır.

Yeniden üretme komutu proje klasöründen çalışır. Orijinal dosyaları değiştirmemek için ayrı klasör kullanın.

    python training/sahne_uret.py yeniden --seed 20261219 --count 120

Geliştirme sırasında 3009 ve 70423 tohumlu farklı sahneler kullanıldı. Son test aynı sahne ailesinin yeni örneklerini içerir. Düz kart ve dairelerin keskin kenarları, gölgeler, bulanıklık, farklı ışıklar ve küçük perspektif değişimleri taklit edilir. Lens distorsiyonu, mekanik yükseklik, karmaşık baskı ve gerçek kamera pozlamasının tamamı modellenmez.

O1 paketinde tohum 20261219 kullanılmıştır. Önceki V10 denemesindeki 521903 tohumunun görüntüleri burada yer almaz. Düzenek numarası yalnızca doğru A4 ve boş masa çiftini seçer. Test, eksik aktarımlarda kısmi puan üretmemek için 120 girdi ve 120 etiketi birlikte arar. Görüntüleri oluşturma ortamı Python 3.12, OpenCV 4.10.0 ve NumPy 1.26.4 idi. Değerlendirme için paketle gelen değişmemiş dosyaları kullanın.
