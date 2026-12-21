"""Deney 3 (AŞ3): BETAE, QUICK, SSAAT için SHAP–LIME tutarlılığı (Tablo 4.9)."""
import numpy as np
import pandas as pd
import config
from data_prep import veri_yukle
from experiment import deney1_yurut
from xai_analysis import lime_yerel, shap_kuresel, shap_lime_karsilastir

ORNEKLER = {"BETAE": "yüksek", "QUICK": "orta", "SSAAT": "negatif"}


def main(df=None):
    df = veri_yukle() if df is None else df
    d1 = deney1_yurut(df)
    X_te, r_te, df_te = d1["X_te"], d1["r_te"], d1["df_test"]
    X_tr = df[df["bolme"] == "egitim"][config.FEATURES]
    _, degerler, _, _ = shap_kuresel(d1["secili_reg_model"], X_te)
    satirlar = []
    for kod, grup in ORNEKLER.items():
        eslesen = df_te.index[df_te["kod"] == kod]
        if len(eslesen) != 1:
            raise ValueError(f"{kod} test kümesinde bulunamadı; kodları kontrol edin: "
                             f"{list(df_te['kod'])}")
        i = df_te.index.get_loc(eslesen[0])
        shap_vec = degerler[i]
        lime_vec = lime_yerel(d1["secili_reg_model"], X_tr, X_te.loc[[eslesen[0]]])
        k = shap_lime_karsilastir(shap_vec, lime_vec, top_k=5)
        tahmin = d1["secili_reg_model"].predict(X_te.loc[[eslesen[0]]])[0]
        satirlar.append({
            "Halka arz": kod, "Grup": grup,
            "Gerceklesen getiri (%)": float(r_te.loc[eslesen[0]]),
            "Tahmin (%)": float(tahmin),
            "Ilk bes ortusme": k["ilkin_bes_ortusme"],
            "Spearman rho (mutlak)": k["spearman_mutlak"], "p (mutlak)": k["p_mutlak"],
            "Spearman rho (isaretli)": k["spearman_isaretli"], "p (isaretli)": k["p_isaretli"],
        })
    tablo = pd.DataFrame(satirlar)
    tablo.round(4).to_csv(config.TABLE_DIR / "tablo_4_9_shap_lime.csv", index=False)
    print("== Tablo 4.9 – SHAP ve LIME açıklamalarının tutarlılığı ==")
    print(tablo.round(4).to_string(index=False))
    print("
Not: SSAAT için raporda işaretli katkı korelasyonu (ρ = 0,424) ayrıca verilmiştir;")
    print("buradaki 'Spearman rho (isaretli)' sütunu aynı büyüklüğü üretir.")
    return tablo


if __name__ == "__main__":
    main()
