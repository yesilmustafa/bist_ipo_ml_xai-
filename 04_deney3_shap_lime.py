# %% [markdown]
# # 04 — Deney 3: Tahmin Gerekçelerinin Yorumlanabilirliği (AŞ3)
# BETAE (yüksek), QUICK (orta) ve SSAAT (negatif) için SHAP–LIME karşılaştırması.

# %%
import sys
from pathlib import Path
sys.path.append(str(Path.cwd().parent))
import numpy as np
import pandas as pd
import config
from data_prep import veri_yukle
from experiment import deney1_yurut
from xai_analysis import lime_yerel, shap_kuresel, shap_lime_karsilastir

df = veri_yukle(config.DATA_FILE)
d1 = deney1_yurut(df)
X_te, r_te, df_te = d1["X_te"], d1["r_te"], d1["df_test"]
X_tr = df[df["bolme"] == "egitim"][config.FEATURES]
_, degerler, _, adlar = shap_kuresel(d1["secili_reg_model"], X_te)

# %% [markdown]
# ## Seçili üç halka arz için yerel açıklamalar

# %%
satirlar = []
for kod in ["BETAE", "QUICK", "SSAAT"]:
    eslesen = df_te.index[df_te["kod"] == kod]
    i = df_te.index.get_loc(eslesen[0])
    shap_vec, lime_vec = degerler[i], lime_yerel(d1["secili_reg_model"], X_tr, X_te.loc[[eslesen[0]]])
    k = shap_lime_karsilastir(shap_vec, lime_vec, top_k=5)
    satirlar.append({"kod": kod, "gerceklesen": float(r_te.loc[eslesen[0]]),
                     "tahmin": float(d1["secili_reg_model"].predict(X_te.loc[[eslesen[0]]])[0]),
                     **k})
pd.DataFrame(satirlar).round(4)

# %% [markdown]
# ## Örnek: BETAE için SHAP ve LIME katkılarının yan yana karşılaştırması

# %%
i = df_te.index.get_loc(df_te.index[df_te["kod"] == "BETAE"][0])
shap_vec = degerler[i]
lime_vec = lime_yerel(d1["secili_reg_model"], X_tr, X_te.loc[[df_te.index[df_te["kod"] == "BETAE"][0]]])
pd.DataFrame({"SHAP": shap_vec, "LIME": lime_vec}, index=adlar).sort_values(
    "SHAP", key=np.abs, ascending=False).round(4)
