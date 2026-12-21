"""Deney 1 (AŞ1): naif temeller, OLS/lojistik regresyon ve ML algoritmalarının
aynı zaman sıralı katlar ve test kümesi üzerinde karşılaştırılması (Bölüm 3.6)."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
import config
from data_prep import X_y_ayir
from evaluation import (diebold_mariano_hln, regresyon_olcutleri,
                        siniflandirma_olcutleri, wilcoxon_testi)
from models import regresyon_modelleri, siniflandirma_modelleri


def _cv_ortalamasi(model, X, y, cv, proba=False):
    """Seçilen hiperparametrelerle kat kat ölçüt; Tablo 4.4/4.5'in CV sütunları."""
    kayit = []
    for tr, va in cv.split(X):
        m = clone(model)
        m.fit(X.iloc[tr], y.iloc[tr])
        if proba:
            p = m.predict_proba(X.iloc[va])[:, 1]
            kayit.append(siniflandirma_olcutleri(y.iloc[va], p))
        else:
            kayit.append(regresyon_olcutleri(y.iloc[va], m.predict(X.iloc[va])))
    return pd.DataFrame(kayit).mean()


def _cift_testleri(kayiplar):
    adlar = list(kayiplar)
    satirlar = []
    for i, a in enumerate(adlar):
        for b in adlar[i + 1:]:
            dm, p_dm = diebold_mariano_hln(kayiplar[a], kayiplar[b])
            w, p_w = wilcoxon_testi(kayiplar[a], kayiplar[b])
            satirlar.append({"model1": a, "model2": b, "DM": dm,
                             "DM p": p_dm, "W": w, "W p": p_w})
    return pd.DataFrame(satirlar)


def deney1_yurut(df):
    X, y_reg, y_clf = X_y_ayir(df)
    eg = (df["bolme"] == "egitim").values
    X_tr, X_te = X[eg], X[~eg]
    r_tr, r_te = y_reg[eg], y_reg[~eg]
    c_tr, c_te = y_clf[eg], y_clf[~eg]

    tscv = TimeSeriesSplit(n_splits=config.N_SPLITS, test_size=config.CV_TEST_SIZE)
    cikti = {}

    # ---------------- Regresyon (Tablo 4.4) ----------------
    satirlar, kayiplar, fitted, en_iyi_reg = [], {}, {}, {}

    # Naif ortalama: eğitim (kat) ortalamasını tahmin eder
    ort_tr = r_tr.mean()
    tahmin = np.full(len(r_te), ort_tr)
    kayiplar["Naif ortalama"] = (r_te.values - tahmin) ** 2
    cv_k = [regresyon_olcutleri(r_tr.iloc[va], np.full(len(va), r_tr.iloc[tr].mean()))
            for tr, va in tscv.split(X_tr)]
    cv_naif = pd.DataFrame(cv_k).mean()
    m = regresyon_olcutleri(r_te, tahmin)
    satirlar.append({"Model": "Naif ortalama", "CV RMSE": cv_naif["RMSE"],
                     "CV MAE": cv_naif["MAE"], "CV R2": cv_naif["R2"],
                     "Test RMSE": m["RMSE"], "Test MAE": m["MAE"], "Test R2": m["R2"]})

    for ad, (hat, izgara) in regresyon_modelleri().items():
        if izgara:
            gs = GridSearchCV(hat, izgara, cv=tscv,
                              scoring="neg_root_mean_squared_error", n_jobs=-1)
            gs.fit(X_tr, r_tr)
            model, en_iyi_reg[ad] = gs.best_estimator_, gs.best_params_
        else:
            model = hat
        cv_m = _cv_ortalamasi(model, X_tr, r_tr, tscv)
        model.fit(X_tr, r_tr)
        fitted[ad] = model
        tahmin = model.predict(X_te)
        kayiplar[ad] = (r_te.values - tahmin) ** 2
        m = regresyon_olcutleri(r_te, tahmin)
        satirlar.append({"Model": ad, "CV RMSE": cv_m["RMSE"], "CV MAE": cv_m["MAE"],
                         "CV R2": cv_m["R2"], "Test RMSE": m["RMSE"],
                         "Test MAE": m["MAE"], "Test R2": m["R2"]})

    reg_tablo = pd.DataFrame(satirlar).sort_values("CV RMSE").reset_index(drop=True)
    secili_reg_adi = reg_tablo.iloc[0]["Model"]  # seçim: en düşük CV RMSE
    cikti.update(reg_tablo=reg_tablo, secili_reg_adi=secili_reg_adi,
                 secili_reg_model=fitted[secili_reg_adi], kayip_reg=kayiplar,
                 en_iyi_param_reg=en_iyi_reg, cift_test_reg=_cift_testleri(kayiplar))

    # ---------------- Sınıflandırma (Tablo 4.5) ----------------
    satirlar, kayiplar_c, fitted_c, en_iyi_clf = [], {}, {}, {}

    sinif = c_tr.value_counts().idxmax()  # çoğunluk sınıfı
    p_naif = np.full(len(c_te), float(sinif))
    kayiplar_c["Çoğunluk sınıfı"] = (p_naif - c_te.values) ** 2  # Brier kaybı
    cv_k = []
    for tr, va in tscv.split(X_tr):
        kat_sinif = c_tr.iloc[tr].value_counts().idxmax()
        p = np.full(len(va), float(kat_sinif))
        cv_k.append(siniflandirma_olcutleri(c_tr.iloc[va], p))
    cv_naif = pd.DataFrame(cv_k).mean()
    m = siniflandirma_olcutleri(c_te, p_naif)
    satirlar.append({"Model": "Çoğunluk sınıfı", "CV AUC": cv_naif["AUC"],
                     "CV F1": cv_naif["F1"], "CV Dogruluk": cv_naif["Dogruluk"],
                     "Test AUC": m["AUC"], "Test F1": m["F1"],
                     "Test Dogruluk": m["Dogruluk"]})

    for ad, (hat, izgara) in siniflandirma_modelleri().items():
        if izgara:
            gs = GridSearchCV(hat, izgara, cv=tscv, scoring="roc_auc", n_jobs=-1)
            gs.fit(X_tr, c_tr)
            model, en_iyi_clf[ad] = gs.best_estimator_, gs.best_params_
        else:
            model = hat
        cv_m = _cv_ortalamasi(model, X_tr, c_tr, tscv, proba=True)
        model.fit(X_tr, c_tr)
        fitted_c[ad] = model
        p = model.predict_proba(X_te)[:, 1]
        kayiplar_c[ad] = (p - c_te.values) ** 2
        m = siniflandirma_olcutleri(c_te, p)
        satirlar.append({"Model": ad, "CV AUC": cv_m["AUC"], "CV F1": cv_m["F1"],
                         "CV Dogruluk": cv_m["Dogruluk"], "Test AUC": m["AUC"],
                         "Test F1": m["F1"], "Test Dogruluk": m["Dogruluk"]})

    clf_tablo = (pd.DataFrame(satirlar).sort_values("CV AUC", ascending=False)
                 .reset_index(drop=True))
    secili_clf_adi = clf_tablo.iloc[0]["Model"]  # seçim: en yüksek CV AUC
    secili_clf_model = fitted_c[secili_clf_adi]

    # Karışıklık matrisi (Tablo 4.6; eşik 0,5)
    p_sec = secili_clf_model.predict_proba(X_te)[:, 1]
    km = confusion_matrix(c_te, (p_sec >= 0.5).astype(int))  # [[TN,FP],[FN,TP]]
    karisiklik = pd.DataFrame(
        [[km[1, 1], km[1, 0]], [km[0, 1], km[0, 0]]],
        index=["Gerçek: tavan", "Gerçek: tavan değil"],
        columns=["Tahmin: tavan", "Tahmin: tavan değil"])

    # Anlamlılık testleri (Tablo 4.7): seçilen vs. temel model
    testler = []
    dm, p_dm = diebold_mariano_hln(kayiplar[secili_reg_adi], kayiplar["Naif ortalama"])
    w, p_w = wilcoxon_testi(kayiplar[secili_reg_adi], kayiplar["Naif ortalama"])
    testler.append({"Görev": "Regresyon (hata karesi)",
                    "Karsilastirma": f"{secili_reg_adi} – naif ortalama",
                    "DM": dm, "DM p": p_dm, "Wilcoxon W": w, "Wilcoxon p": p_w})

    dm, p_dm = diebold_mariano_hln(kayiplar_c[secili_clf_adi], kayiplar_c["Çoğunluk sınıfı"])
    w, p_w = wilcoxon_testi(kayiplar_c[secili_clf_adi], kayiplar_c["Çoğunluk sınıfı"])
    testler.append({"Görev": "Sınıflandırma (Brier skoru)",
                    "Karsilastirma": f"{secili_clf_adi} – çoğunluk sınıfı",
                    "DM": dm, "DM p": p_dm, "Wilcoxon W": w, "Wilcoxon p": p_w})

    cikti.update(clf_tablo=clf_tablo, secili_clf_adi=secili_clf_adi,
                 secili_clf_model=secili_clf_model, karisiklik=karisiklik,
                 test_tablo=pd.DataFrame(testler), kayip_clf=kayiplar_c,
                 en_iyi_param_clf=en_iyi_clf, cift_test_clf=_cift_testleri(kayiplar_c),
                 X_te=X_te, r_te=r_te, c_te=c_te, df_test=df[~eg].copy())
    return cikti
