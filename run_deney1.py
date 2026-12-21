"""Deney 1 çıktıları: Tablo 3.4 (hiperparametreler), 4.4, 4.5, 4.6, 4.7."""
import pandas as pd
import config
from data_prep import veri_yukle
from experiment import deney1_yurut


def hiperparametre_tablosu(en_iyi_param):
    return pd.DataFrame([{"Model": m, "Secilen degerler": str(p)}
                         for m, p in en_iyi_param.items()])


def main(df=None):
    df = veri_yukle() if df is None else df
    d1 = deney1_yurut(df)
    d1["reg_tablo"].round(3).to_csv(config.TABLE_DIR / "tablo_4_4_regresyon.csv", index=False)
    d1["clf_tablo"].round(3).to_csv(config.TABLE_DIR / "tablo_4_5_siniflandirma.csv", index=False)
    d1["karisiklik"].to_csv(config.TABLE_DIR / "tablo_4_6_karisiklik.csv")
    d1["test_tablo"].round(4).to_csv(config.TABLE_DIR / "tablo_4_7_anlamlilik.csv", index=False)
    hiperparametre_tablosu(d1["en_iyi_param_reg"]).to_csv(
        config.TABLE_DIR / "tablo_3_4_regresyon_secilen.csv", index=False)
    hiperparametre_tablosu(d1["en_iyi_param_clf"]).to_csv(
        config.TABLE_DIR / "tablo_3_4_siniflandirma_secilen.csv", index=False)
    print("== Tablo 4.4 – Regresyon (CV RMSE'ye göre) ==")
    print(d1["reg_tablo"].round(3).to_string(index=False))
    print("
== Tablo 4.5 – Sınıflandırma (CV AUC'ye göre) ==")
    print(d1["clf_tablo"].round(3).to_string(index=False))
    print("
== Tablo 4.6 – Karışıklık matrisi ==")
    print(d1["karisiklik"].to_string())
    print("
== Tablo 4.7 – Anlamlılık testleri ==")
    print(d1["test_tablo"].round(4).to_string(index=False))
    print("
Seçilen modeller:", d1["secili_reg_adi"], "/", d1["secili_clf_adi"])
    print("
Tüm model çiftleri – regresyon DM/Wilcoxon:")
    print(d1["cift_test_reg"].round(4).to_string(index=False))
    return d1


if __name__ == "__main__":
    main()
