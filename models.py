"""Ön işleme hatları, algoritmalar ve hiperparametre izgaraları.
Not: Rapordaki Tablo 3.4'te 'denenen değerler' hücreleri boş olduğundan aşağıdaki
izgaralar yöntem bölümündeki anlatıyla (sığ ağaçlar, düşük öğrenme oranı,
alt örnekleme, L2 cezası, doğrusal+RBF çekirdek) uyumlu önerilerdir; kendi
arama uzayınız farklıysa yalnızca buradan güncelleyin."""
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from xgboost import XGBClassifier, XGBRegressor
import config

R = config.RANDOM_STATE

RF_IZGARA = {
    "model__n_estimators": [300, 500],
    "model__max_depth": [None, 6, 10],
    "model__min_samples_leaf": [1, 3, 5],
    "model__max_features": ["sqrt", 0.5, 1.0],
}

XGB_IZGARA = {
    "model__n_estimators": [100, 300],
    "model__max_depth": [2, 3, 4],
    "model__learning_rate": [0.03, 0.1],
    "model__reg_lambda": [1.0, 5.0],
    "model__subsample": [0.8, 1.0],
}

LGBM_IZGARA = {
    "model__n_estimators": [100, 300],
    "model__num_leaves": [7, 15, 31],
    "model__learning_rate": [0.03, 0.1],
    "model__reg_lambda": [0.0, 1.0],
    "model__min_child_samples": [10, 20],
}

MLP_IZGARA = {
    "model__hidden_layer_sizes": [(16,), (32,), (16, 8)],
    "model__alpha": [0.001, 0.01, 0.1],
    "model__learning_rate_init": [0.001, 0.01],
}

SVM_IZGARA = {
    "model__kernel": ["linear", "rbf"],
    "model__C": [0.1, 1.0, 10.0],
    "model__gamma": ["scale"],
}


def on_isleme_hatti():
    """Medyan doldurma + z-skoru sürekli değişkenlere; kuklalar passthrough.
    Hat, her CV katında yalnızca eğitim verisinden öğrenilir (bilgi sızıntısı yok)."""
    sayisal = Pipeline([
        ("doldurma", SimpleImputer(strategy="median")),  # iskontodaki 12 eksik
        ("olcekleme", StandardScaler()),                 # z-skoru
    ])
    return ColumnTransformer(
        [("sayisal", sayisal, config.CONTINUOUS_FEATURES),
         ("kukla", "passthrough", config.DUMMY_FEATURES)],
        verbose_feature_names_out=False,
    )


def _hat(estimator):
    return Pipeline([("on_isleme", on_isleme_hatti()), ("model", estimator)])


def regresyon_modelleri():
    return {
        "OLS": (_hat(LinearRegression()), {}),
        "RF": (_hat(RandomForestRegressor(random_state=R)), RF_IZGARA),
        "XGBoost": (_hat(XGBRegressor(random_state=R, objective="reg:squarederror",
                                      tree_method="hist")), XGB_IZGARA),
        "LightGBM": (_hat(LGBMRegressor(random_state=R, verbose=-1)), LGBM_IZGARA),
        "YSA (MLP)": (_hat(MLPRegressor(random_state=R, max_iter=5000,
                                        early_stopping=True)), MLP_IZGARA),
        "SVR": (_hat(SVR()), {**SVM_IZGARA, "model__epsilon": [0.1, 0.5, 1.0]}),
    }


def siniflandirma_modelleri():
    return {
        "Lojistik regresyon": (_hat(LogisticRegression(max_iter=5000, random_state=R)), {}),
        "RF": (_hat(RandomForestClassifier(random_state=R)), RF_IZGARA),
        "XGBoost": (_hat(XGBClassifier(random_state=R, eval_metric="logloss",
                                       tree_method="hist")), XGB_IZGARA),
        "LightGBM": (_hat(LGBMClassifier(random_state=R, verbose=-1)), LGBM_IZGARA),
        "YSA (MLP)": (_hat(MLPClassifier(random_state=R, max_iter=5000,
                                         early_stopping=True)), MLP_IZGARA),
        "SVM": (_hat(SVC(probability=True, random_state=R)), SVM_IZGARA),
    }
