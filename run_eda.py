"""Tanımlayıcı analizler: Tablo 4.1, 4.2, 4.3 ve Şekil 4.1."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import skew
import config
from data_prep import veri_yukle


def tablo_4_1(df):
    d = df.copy()
    d["yil"] = d["ilk_islem_tarihi"].dt.year
    g = d.groupby("yil").agg(
        Model_orneklem=("kod", "count"),
        Buyukluk_milyar_tl=("arz_buyuklugu", lambda s: s.sum() / 1e9),
        Ort_getiri=("ilk_gun_getiri", "mean"),
        Medyan=("ilk_gun_getiri", "median"),
        Tavan_orani=("ilk_gun_tavan", "mean"),
    )
    g["Tavan_orani"] *= 100
    if config.TUM_ARZLAR_FILE.exists():
        tum = pd.read_csv(config.TUM_ARZLAR_FILE)
        tum["yil"] = pd.to_datetime(tum["ilk_islem_tarihi"], dayfirst=True).dt.year
        g.insert(0, "Tum_pay_arzi", tum["yil"].value_counts().sort_index())
    toplam = pd.DataFrame(g.sum(axis=0)).T
    toplam["Ort_getiri"] = d["ilk_gun_getiri"].mean()
    toplam["Medyan"] = d["ilk_gun_getiri"].median()
    toplam["Tavan_orani"] = 100 * d["ilk_gun_tavan"].mean()
    toplam.index = ["Toplam"]
    return pd.concat([g, toplam])


def tablo_4_2(df):
    g = df.groupby("sektor").agg(
        n=("kod", "count"), Ort_getiri=("ilk_gun_getiri", "mean"),
        Tavan_orani=("ilk_gun_tavan", "mean")).sort_values("n", ascending=False)
    g["Pay"] = 100 * g["n"] / len(df)
    g["Tavan_orani"] *= 100
    return g


def tablo_4_3(df):
    tanimlar = [
        ("İlk gün getirisi (%)", "ilk_gun_getiri", 1),
        ("Halka arz fiyatı (TL)", "halka_arz_fiyati", 1),
        ("Arz büyüklüğü (milyon TL)", "arz_buyuklugu", 1e6),
        ("Katılımcı sayısı (bin kişi)", "katilimci_sayisi", 1e3),
        ("Halka arz iskontosu (%)", "halka_arz_iskontosu", 1),
        ("BIST 100 30G getiri (%)", "bist100_30g_getiri", 1),
        ("USD/TRY 30G değişim (%)", "usdtry_30g_degisim", 1),
        ("TCMB politika faizi (%)", "politika_faizi", 1),
        ("Önceki 30 gün arz sayısı", "onceki_30gun_arz_sayisi", 1),
    ]
    satirlar = []
    for etiket, sutun, bol in tanimlar:
        s = df[sutun].dropna() / bol
        satirlar.append({"Değişken": etiket, "n": len(s), "Ort.": s.mean(),
                         "Medyan": s.median(), "SS": s.std(), "Min": s.min(),
                         "Maks": s.max(), "Çarpıklık": skew(s)})
    return pd.DataFrame(satirlar)


def sekil_4_1(df):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(df["ilk_gun_getiri"], bins=np.linspace(-10.5, 10.5, 22),
            color="#3572b0", edgecolor="white")
    ax.axvline(config.LIMIT_UP_THRESHOLD, color="crimson", ls="--",
               label=f"Tavan eşiği (%{config.LIMIT_UP_THRESHOLD})")
    ax.set_xlabel("İlk gün getirisi (%)")
    ax.set_ylabel("Halka arz sayısı")
    ax.set_title(f"BİST halka arzlarında ilk gün getirisinin dağılımı (n = {len(df)})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "sekil_4_1_getiri_dagilimi.png", dpi=200)
    plt.close(fig)


def main(df=None):
    df = veri_yukle() if df is None else df
    t41, t42, t43 = tablo_4_1(df), tablo_4_2(df), tablo_4_3(df)
    t41.round(2).to_csv(config.TABLE_DIR / "tablo_4_1_yillik.csv")
    t42.round(2).to_csv(config.TABLE_DIR / "tablo_4_2_sektor.csv")
    t43.round(2).to_csv(config.TABLE_DIR / "tablo_4_3_tanimlayici.csv", index=False)
    sekil_4_1(df)
    print("== Tablo 4.1 ==")
    print(t41.round(2).to_string())
    print("
== Tablo 4.2 ==")
    print(t42.round(2).to_string())
    print("
== Tablo 4.3 ==")
    print(t43.round(2).to_string(index=False))
    print("
Özet: tavan oranı %.1f%%; pozitif getiri %.1f%%; negatif getiri %d arz; "
          "taban kapanış %d arz; çarpıklık %.2f"
          % (100 * df["ilk_gun_tavan"].mean(),
             100 * (df["ilk_gun_getiri"] > 0).mean(),
             (df["ilk_gun_getiri"] < 0).sum(),
             (df["ilk_gun_getiri"] <= -config.LIMIT_UP_THRESHOLD).sum(),
             df["ilk_gun_getiri"].skew()))
    return t41, t42, t43


if __name__ == "__main__":
    main()
