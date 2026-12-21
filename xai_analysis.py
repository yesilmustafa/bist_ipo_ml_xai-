"""Deney 2 ve 3: TreeSHAP (küresel/yerel) ve LIME ile tutarlılık denetimi (Bölüm 3.5.4)."""
import numpy as np
import pandas as pd
import shap
from lime import lime_tabular
from scipy.stats import spearmanr
import config


def _bilesenleri_ayir(hat):
    return hat.named_steps["on_isleme"], hat.named_steps["model"]


def shap_kuresel(secili_reg_hat, X_test):
    """TreeSHAP ile test kümesi (n = 19) üzerinden küresel önem (Tablo 4.8, Şekil 4.2)."""
    on_isleme, model = _bilesenleri_ayir(secili_reg_hat)
    Xt = on_isleme.transform(X_test)
    adlar = list(on_isleme.get_feature_names_out())
    degerler = shap.TreeExplainer(model).shap_values(Xt)
    tablo = pd.DataFrame({
        "degisken": adlar,
        "ort_mutlak_shap": np.abs(degerler).mean(axis=0),
        "ort_shap": degerler.mean(axis=0),
    })
    tablo["goreli_pay"] = 100.0 * tablo["ort_mutlak_shap"] / tablo["ort_mutlak_shap"].sum()
    tablo = tablo.sort_values("ort_mutlak_shap", ascending=False).reset_index(drop=True)
    tablo.insert(0, "sira", np.arange(1, len(tablo) + 1))
    return tablo, degerler, Xt, adlar


def lime_yerel(secili_reg_hat, X_egitim, x_test_satiri):
    """LIME yerel katkıları (girdi uzayı: ölçeklenmiş veri; ayrıklaştırma kapalı)."""
    on_isleme, model = _bilesenleri_ayir(secili_reg_hat)
    X_tr_t = on_isleme.transform(X_egitim)
    x_t = on_isleme.transform(x_test_satiri)[0]
    adlar = list(on_isleme.get_feature_names_out())
    aciklayici = lime_tabular.LimeTabularExplainer(
        X_tr_t, feature_names=adlar, mode="regression",
        discretize_continuous=False, random_state=config.RANDOM_STATE)
    aciklama = aciklayici.explain_instance(x_t, model.predict, num_features=len(adlar))
    vektor = np.zeros(len(adlar))
    for dizin, agirlik in aciklama.as_list():  # ayrıklaştırma kapalı => dizin = sütun no
        vektor[int(dizin)] = agirlik
    return vektor


def shap_lime_karsilastir(shap_vektoru, lime_vektoru, top_k=5):
    """İlk-k değişken örtüşmesi + Spearman sıra korelasyonu (Tablo 4.9)."""
    s, l = np.asarray(shap_vektoru, float), np.asarray(lime_vektoru, float)
    ortusme = len(set(np.argsort(-np.abs(s))[:top_k]) & set(np.argsort(-np.abs(l))[:top_k]))
    rho_m, p_m = spearmanr(np.abs(s), np.abs(l))
    rho_i, p_i = spearmanr(s, l)
    return {"ilkin_bes_ortusme": f"{ortusme}/{top_k}",
            "spearman_mutlak": float(rho_m), "p_mutlak": float(p_m),
            "spearman_isaretli": float(rho_i), "p_isaretli": float(p_i)}
