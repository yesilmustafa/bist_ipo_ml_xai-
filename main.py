"""Tüm analizi sırayla çalıştırır: EDA + Deney 1–3. Çıktılar outputs/ altına yazılır."""
import warnings
warnings.filterwarnings("ignore")
import run_deney1
import run_deney2
import run_deney3
import run_eda
from data_prep import veri_yukle


def main():
    df = veri_yukle()
    run_eda.main(df)
    d1 = run_deney1.main(df)
    run_deney2.main(df)
    run_deney3.main(df)
    return d1


if __name__ == "__main__":
    main()
