"""Değerlendirme ölçütleri (Tablo 3.2) ve istatistiksel karşılaştırma (Bölüm 3.5.3)."""
import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, r2_score, roc_auc_score


def regresyon_olcutleri(y, y_tahmin):
    y = np.asarray(y, float)
    y_tahmin = np.asarray(y_tahmin, float)
    hata = y - y_tahmin
    return {
        "RMSE": float(np.sqrt(np.mean(hata ** 2))),
        "MAE": float(np.mean(np.abs(hata))),
        "R2": float(r2_score(y, y_tahmin)),
    }


def siniflandirma_olcutleri(y, p, esik=0.5):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    yhat = (p >= esik).astype(int)
    return {
        "AUC": float(roc_auc_score(y, p)),
        "F1": float(f1_score(y, yhat, zero_division=0)),
        "Dogruluk": float(accuracy_score(y, yhat)),
    }


def diebold_mariano_hln(kayip1, kayip2, h=1):
    """HLN düzeltmeli Diebold–Mariano testi.
    DM* = DM * sqrt((n + 1 - 2h + h(h-1)/n) / n); p, t(n-1) dağılımından.
    kayip1/kayip2: test gözlemlerine ait kayıp serileri (regresyonda hata karesi,
    sınıflandırmada Brier). Rapor değerleriyle doğrulanmıştır (h=1, n=19)."""
    d = np.asarray(kayip1, float) - np.asarray(kayip2, float)
    n = d.size
    dbar = d.mean()
    dd = d - dbar
    varyans = np.dot(dd, dd) / n
    for gecikme in range(1, h):
        varyans += 2.0 * np.dot(dd[gecikme:], dd[:-gecikme]) / n
    dm = dbar / np.sqrt(varyans / n)
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2.0 * stats.t.sf(np.abs(dm), df=n - 1)
    return float(dm), float(p)


def wilcoxon_testi(kayip1, kayip2):
    d = np.asarray(kayip1, float) - np.asarray(kayip2, float)
    w, p = stats.wilcoxon(d)
    return float(w), float(p)
