# %% [markdown]
# # 02 — Deney 1: Algoritmaların Karşılaştırmalı Başarımı (AŞ1)
# Zaman sıralı bölme (106/19), üç katlı genişleyen pencere CV, Tablo 4.4–4.7.

# %%
import sys
from pathlib import Path
sys.path.append(str(Path.cwd().parent))
import config
from data_prep import veri_yukle
from experiment import deney1_yurut

df = veri_yukle(config.DATA_FILE)
d1 = deney1_yurut(df)

# %% [markdown]
# ## Tablo 4.4 — Regresyon model başarımları (CV RMSE'ye göre sıralı)

# %%
d1["reg_tablo"].round(3)

# %% [markdown]
# ## Tablo 4.5 — Sınıflandırma (ilk gün tavan) model başarımları (CV AUC'ye göre)

# %%
d1["clf_tablo"].round(3)

# %% [markdown]
# ## Tablo 4.6 — Seçilen YSA modelinin karışıklık matrisi (n = 19)

# %%
d1["karisiklik"]

# %% [markdown]
# ## Tablo 4.7 — Seçilen modeller ile temel modeller arasındaki anlamlılık testleri

# %%
d1["test_tablo"].round(4)

# %% [markdown]
# ## Ek: tüm model çiftleri DM (HLN) / Wilcoxon sonuçları

# %%
display(d1["cift_test_reg"].round(4))
d1["cift_test_clf"].round(4)
