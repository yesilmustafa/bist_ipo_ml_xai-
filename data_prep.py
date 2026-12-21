"""Veri yükleme, özellik mühendisliği ve zaman sıralı bölme (Bölüm 3.2–3.4)."""
import numpy as np
import pandas as pd
import config

HAM_SUTUNLAR = [
    "kod", "ilk_islem_tarihi", "halka_arz_fiyati", "ilk_gun_kapanis_fiyati",
    "satis_nominal_pay", "katilimci_sayisi", "halka_arz_iskontosu",
    "yildiz_pazar", "dagitim_yontemi", "lider_araci_kurumu", "sektor",
    "bist100_30g_getiri", "usdtry_30g_degisim", "politika_faizi",
]


def ozellik_muhendisligi(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ilk_islem_tarihi"] = pd.to_datetime(df["ilk_islem_tarihi"], dayfirst=True)
    df = df.sort_values("ilk_islem_tarihi").reset_index(drop=True)
    assert len(df) == config.TRAIN_SIZE + config.TEST_SIZE, (
        f"Örneklem {config.TRAIN_SIZE + config.TEST_SIZE} satır olmalı; gelen: {len(df)}"
    )

    # Hedef: ilk gün getirisi (Eş. 1.1) ve tavan tanımı (Bölüm 3.3)
    p0 = df["halka_arz_fiyati"]
    p1 = df["ilk_gun_kapanis_fiyati"]
    df["ilk_gun_getiri"] = (p1 - p0) / p0 * 100.0
    df["ilk_gun_tavan"] = (df["ilk_gun_getiri"] >= config.LIMIT_UP_THRESHOLD).astype(int)

    # Log dönüşümleri (sağa çarpık değişkenler)
    df["arz_buyuklugu"] = p0 * df["satis_nominal_pay"]  # TL
    df["arz_buyuklugu_ln"] = np.log(df["arz_buyuklugu"])
    df["katilimci_sayisi_ln"] = np.log(df["katilimci_sayisi"])

    # Önceki 30 gün arz sayısı (yalnızca geçmiş bilgi kullanılır)
    t = df["ilk_islem_tarihi"]
    df["onceki_30gun_arz_sayisi"] = [
        int(((t < d) & (t >= d - pd.Timedelta(days=30))).sum()) for d in t
    ]

    # İlk 5 aracı kurum: eğitim kümesinden (Bölüm 3.4: Info, Halk, Tera, Deniz, A1 Capital)
    egitim_kurum = df.iloc[:config.TRAIN_SIZE]["lider_araci_kurumu"]
    ilk5 = egitim_kurum.value_counts().head(5).index.tolist()
    df["ilk5_araci_kurumu"] = df["lider_araci_kurumu"].isin(ilk5).astype(int)
    print("İlk 5 aracı kurum (eğitim kümesinden):", ilk5)

    # Kuklalar
    df["esit_dagitim"] = (df["dagitim_yontemi"].astype(str).str.lower() == "esit").astype(int)
    for s in ["Uretim", "Gida", "Teknoloji", "Enerji", "Finans"]:
        df[f"sektor_{s.lower()}"] = (df["sektor"] == s).astype(int)

    # Zaman sıralı bölme (ilk 106 eğitim, son 19 test)
    df["bolme"] = "test"
    df.loc[df.index[:config.TRAIN_SIZE], "bolme"] = "egitim"
    return df


def veri_yukle(dosya=config.DATA_FILE) -> pd.DataFrame:
    df = pd.read_csv(dosya)
    eksik = set(HAM_SUTUNLAR) - set(df.columns)
    if eksik:
        raise ValueError(f"CSV'de eksik sütun(lar): {sorted(eksik)}")
    return ozellik_muhendisligi(df)


def X_y_ayir(df: pd.DataFrame):
    oz = config.FEATURES
    return df[oz], df[config.TARGET_REG], df[config.TARGET_CLF]
