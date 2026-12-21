"""Deney 2 (AŞ2): seçilen RF modelinde TreeSHAP küresel önem (Tablo 4.8, Şekil 4.2)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import config
from data_prep import veri_yukle
from experiment import deney1_yurut
from xai_analysis import shap_kuresel


def main(df=None):
    df = veri_yukle() if df is None else df
    d1 = deney1_yurut(df)
    tablo, degerler, Xt, adlar = shap_kuresel(d1["secili_reg_model"], d1["X_te"])
    tablo.round(4).to_csv(config.TABLE_DIR / "tablo_4_8_shap_kuresel.csv", index=False)
    # Rapordaki Tablo 4.8 eşleşmesi: sıfır önemlü kuklalar tabloya alınmamıştır.
    print("== Tablo 4.8 – SHAP küresel değişken önem sıralaması ==")
    print(tablo[tablo["ort_mutlak_shap"] > 0].round(4).to_string(index=False))
    shap.summary_plot(degerler, Xt, feature_names=adlar, plot_type="bar", show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 5)
    fig.savefig(config.FIGURE_DIR / "sekil_4_2_shap_onem.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"
Şekil 4.2 kaydedildi: {config.FIGURE_DIR / 'sekil_4_2_shap_onem.png'}")
    return tablo


if __name__ == "__main__":
    main()
