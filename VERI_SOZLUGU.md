# Veri sözlüğü

`halka_arz_veri.csv` dosyasında her satır bir halka arzı temsil eder (n = 125).
Değişkenler raporun Tablo 3.1'i ile uyumludur.

| Sütun | Açıklama | Birim / kodlama | Kaynak |
|---|---|---|---|
| kod | BİST işlem kodu | metin | ArzTakip / KAP |
| sirket | Şirket unvanı | metin | ArzTakip / KAP |
| ilk_islem_tarihi | İlk işlem günü | GG.AA.YYYY | ArzTakip / KAP |
| sektor | Sektör grubu | Üretim, Gıda, Teknoloji, Enerji, Finans, Hizmet ve Diğer | ArzTakip / KAP |
| halka_arz_fiyati | Pay başına satış fiyatı (P0) | TL | ArzTakip / Borsa.Doviz.com |
| ilk_gun_kapanis | İlk işlem günü kapanış fiyatı (P1) | TL | ArzTakip / Borsa.Doviz.com / KAP |
| ilk_gun_getirisi | (P1 − P0) / P0 × 100 | % | hesaplanan |
| ilk_gun_tavan | İlk gün getirisi ≥ %9,5 ise 1 | 0 / 1 | hesaplanan |
| arz_buyuklugu_ln | ln(fiyat × satılan nominal pay) | doğal logaritma | ArzTakip / Borsa.Doviz.com |
| katilimci_sayisi_ln | ln(toplam yatırımcı sayısı) | doğal logaritma | ArzTakip / KAP |
| halka_arz_iskontosu | Fiyat tespit raporu iskontosu (12 eksik) | % | ArzTakip / KAP |
| yildiz_pazar | 1 = Yıldız Pazar, 0 = Ana Pazar | 0 / 1 | ArzTakip / BİST |
| esit_dagitim | 1 = eşit, 0 = oransal dağıtım | 0 / 1 | ArzTakip / KAP |
| ilk5_araci_kurum | Eğitim kümesindeki ilk beş aracı kurumdan biri ise 1 (İnfo, Halk, Tera, Deniz, A1 Capital) | 0 / 1 | ArzTakip / KAP |
| bist100_30g_getiri | İlk işlem öncesi 30 günlük BIST 100 getirisi | % | Yahoo Finance (XU100.IS) |
| usdtry_30g_degisim | İlk işlem öncesi 30 günlük USD/TRY değişimi | % | Yahoo Finance (USDTRY=X) |
| politika_faizi | İlk işlem tarihindeki bir hafta vadeli repo faizi | % | TCMB |
| onceki_30g_arz_sayisi | Önceki 30 günde işlem görmeye başlayan arz sayısı | adet | veri kümesinden hesaplanan |
| kume | Eğitim (ilk 106) veya test (son 19) | egitim / test | hesaplanan |

## Örneklem

- Aday listesi: 146 halka arz
- Çıkarılanlar: ertelenen 2 halka arz (BEWEN, DNYVA) ve 1 yapılandırılmış ürün (DMLKT) → 143 pay halka arzı
- Model örnekleminden çıkarılanlar: 18 yatırım ortaklığı (17 GYO ve BULGS) → **n = 125**
