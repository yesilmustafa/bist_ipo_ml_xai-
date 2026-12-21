# BİST Halka Arz Fiyat Boşluklarının Makine Öğrenmesi Yöntemleriyle Tahmini ve XAI Analizi

Bu depo, Ahmet Yesevi Üniversitesi Bilgisayar Mühendisliği Yüksek Lisans Dönem Projesi kapsamında geliştirilen uçtan uca makine öğrenmesi ve açıklanabilir yapay zeka (SHAP / LIME) analiz hattını içerir.

## Proje Kapsamı ve Temel Ayarlar
- **Örneklem:** `n = 125` halka arz (zaman sıralı bölme: ilk **106** eğitim, son **19** test).
- **Çapraz Doğrulama:** Genişleyen pencereli `TimeSeriesSplit(n_splits=3, test_size=18)`.
- **Hedef Değişkenler:**
  - Regresyon: İlk gün getirisi (`%`)
  - Sınıflandırma: İlk gün tavan durumu (`getiri >= %9,5`)
- **Ön İşleme:** Bilgi sızıntısını önlemek için her katta yalnızca eğitim verisinden öğrenilen medyan doldurma (`halka_arz_iskontosu` eksik değerleri için) ve z-skoru ölçekleme.
- **İstatistiksel Karşılaştırma:** HLN düzeltmeli Diebold–Mariano (DM) testi (`h = 1`, `t(n-1)`) ve Wilcoxon işaretli sıra testi.
- **Açıklanabilirlik (XAI):** Seçilen regresyon modeli üzerinde TreeSHAP küresel önem sıralaması ve seçili örnekler (`BETAE`, `QUICK`, `SSAAT`) için SHAP–LIME tutarlılık analizi.

## Klasör ve Dosya Yapısı

```text
bist_ipo_ml_xai/
├── requirements.txt
├── config.py
├── data_prep.py
├── models.py
├── evaluation.py
├── experiment.py
├── xai_analysis.py
├── run_eda.py
├── run_deney1.py
├── run_deney2.py
├── run_deney3.py
├── main.py
├── data/
│   ├── bist_ipo_veri.csv
│   └── tum_pay_arzlari.csv
└── notebooks/
    ├── 01_tanimlayici_analiz.py
    ├── 02_deney1_model_karsilastirma.py
    ├── 03_deney2_shap.py
    └── 04_deney3_shap_lime.py
```

> **Not:** Dosyaları GitHub kök dizinine düz yüklediyseniz çalıştırmadan önce `data/` ve `notebooks/` klasörlerine taşıyın veya `config.py` içindeki yolları kendi dizin düzeninize göre güncelleyin.

## Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt
python main.py
```

İsteğe bağlı olarak adımları ayrı ayrı çalıştırabilirsiniz:

```bash
python run_eda.py
python run_deney1.py
python run_deney2.py
python run_deney3.py
```

Jupytext defterlerini `.ipynb` formatına çevirmek için:

```bash
jupytext --to ipynb notebooks/*.py
```

## Üretilen Çıktılar (`outputs/`)
- **Tablolar (`outputs/tables/`):** Tablo 3.4 (seçilen hiperparametreler), Tablo 4.1–4.3 (tanımlayıcı istatistikler), Tablo 4.4–4.7 (Deney 1 model, karışıklık matrisi ve anlamlılık testleri), Tablo 4.8 (SHAP küresel önem), Tablo 4.9 (SHAP–LIME tutarlılığı).
- **Grafikler (`outputs/figures/`):** Şekil 4.1 (getiri dağılımı), Şekil 4.2 (küresel SHAP önem grafiği).

## Notlar
- Raporun Tablo 3.4 bölümündeki *denenen değerler* hücreleri boş olduğundan `models.py` içindeki arama uzayları yöntem açıklamasıyla uyumlu öneri niteliğindedir.
- Deney 3 çıktıları için test kümesinde `BETAE`, `QUICK` ve `SSAAT` kodlarının bulunması beklenir.
- Depo bağlantısı (rapor/atıf için): `https://github.com/yesilmustafa/bist_ipo_ml_xai---HALKA-ARZ-F-YAT-BO-LUKLARININ-MAK-NE-RENMES-Y-NTEMLER-YLE-TAHM-N---`
