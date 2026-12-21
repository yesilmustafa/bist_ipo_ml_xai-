# %% [markdown]
# # 01 — Tanımlayıcı İstatistikler ve Keşifsel Veri Analizi
# Tablo 4.1, 4.2, 4.3 ve Şekil 4.1'in üretilmesi.

# %%
import sys
from pathlib import Path
sys.path.append(str(Path.cwd().parent))  # proje kökünü yola ekle
import config
import run_eda
from data_prep import veri_yukle

df = veri_yukle(config.DATA_FILE)
df.head()

# %% [markdown]
# ## Tablo 4.1 — BİST halka arz piyasası yıllık özet istatistikleri

# %%
run_eda.tablo_4_1(df).round(2)

# %% [markdown]
# ## Tablo 4.2 — Örneklemin sektörel dağılımı

# %%
run_eda.tablo_4_2(df).round(2)

# %% [markdown]
# ## Tablo 4.3 — Temel değişkenlere ait tanımlayıcı istatistikler

# %%
run_eda.tablo_4_3(df).round(2)

# %% [markdown]
# ## Şekil 4.1 — İlk gün getirisinin dağılımı (n = 125)

# %%
import matplotlib.pyplot as plt
import numpy as np

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.hist(df["ilk_gun_getiri"], bins=np.linspace(-10.5, 10.5, 22),
        color="#3572b0", edgecolor="white")
ax.axvline(config.LIMIT_UP_THRESHOLD, color="crimson", ls="--", label="Tavan eşiği (%9,5)")
ax.set_xlabel("İlk gün getirisi (%)")
ax.set_ylabel("Halka arz sayısı")
ax.legend()
plt.show()
print(f"Tavan oranı: {100 * df['ilk_gun_tavan'].mean():.1f}%")
print(f"Pozitif getiri: {100 * (df['ilk_gun_getiri'] > 0).mean():.1f}%")
print(f"Çarpıklık: {df['ilk_gun_getiri'].skew():.2f}")
