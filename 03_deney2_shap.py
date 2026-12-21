# %% [markdown]
# # 03 — Deney 2: SHAP ile Değişken Önem Sıralaması (AŞ2)
# Deney 1'de seçilen RF regresyon modeli üzerinde TreeSHAP (test kümesi, n = 19).

# %%
import sys
from pathlib import Path
sys.path.append(str(Path.cwd().parent))
import matplotlib.pyplot as plt
import shap
import config
from data_prep import veri_yukle
from experiment import deney1_yurut
from xai_analysis import shap_kuresel

df = veri_yukle(config.DATA_FILE)
d1 = deney1_yurut(df)
print("Seçilen regresyon modeli:", d1["secili_reg_adi"])
tablo, degerler, Xt, adlar = shap_kuresel(d1["secili_reg_model"], d1["X_te"])

# %% [markdown]
# ## Tablo 4.8 — SHAP küresel değişken önem sıralaması

# %%
tablo[tablo["ort_mutlak_shap"] > 0].round(4)  # sıfır önemlü kuklalar raporda yoktur

# %% [markdown]
# ## Şekil 4.2 — Küresel SHAP değişken önem grafiği

# %%
shap.summary_plot(degerler, Xt, feature_names=adlar, plot_type="bar", show=False)
plt.show()

# %% [markdown]
# ## Ek: en önemli değişken için SHAP bağımlılık grafiği (yön yorumu için)

# %%
en_onemli = tablo.iloc[0]["degisken"]
j = adlar.index(en_onemli)
shap.dependence_plot(j, degerler, Xt, feature_names=adlar, show=False)
plt.show()
