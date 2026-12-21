"""Proje genelinde kullanılan sabitler ve yollar (Bölüm 3.5.2, 3.7)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"

DATA_FILE = DATA_DIR / "bist_ipo_veri.csv"
TUM_ARZLAR_FILE = DATA_DIR / "tum_pay_arzlari.csv"

RANDOM_STATE = 42  # tüm rastgele süreçlerde sabit tohum
TRAIN_SIZE = 106   # ilk 106 halka arz (04.01.2023–22.05.2026)
TEST_SIZE = 19     # son 19 halka arz (01.07.2026–17.09.2026)
N_SPLITS = 3       # genişleyen pencereli çapraz doğrulama
CV_TEST_SIZE = 18  # TimeSeriesSplit(n_splits=3, test_size=18)

LIMIT_UP_THRESHOLD = 9.5  # getiri >= %9,5 => tavan
TARGET_REG = "ilk_gun_getiri"  # (%)
TARGET_CLF = "ilk_gun_tavan"   # 1/0

CONTINUOUS_FEATURES = [  # medyan doldurma + z-skoru
    "halka_arz_fiyati",
    "arz_buyuklugu_ln",
    "katilimci_sayisi_ln",
    "halka_arz_iskontosu",
    "bist100_30g_getiri",
    "usdtry_30g_degisim",
    "politika_faizi",
    "onceki_30gun_arz_sayisi",
]

DUMMY_FEATURES = [  # dönüştürülmeden geçer
    "yildiz_pazar",
    "esit_dagitim",
    "ilk5_araci_kurumu",
    "sektor_uretim",
    "sektor_gida",
    "sektor_teknoloji",
    "sektor_enerji",
    "sektor_finans",
]

FEATURES = CONTINUOUS_FEATURES + DUMMY_FEATURES

for _d in (DATA_DIR, OUTPUT_DIR, TABLE_DIR, FIGURE_DIR):
    _d.mkdir(parents=True, exist_ok=True)
