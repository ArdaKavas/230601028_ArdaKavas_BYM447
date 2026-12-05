from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

# VERİ KAYNAĞI: Kaggle - Ultimate UFC Dataset (mdabbert)
# https://www.kaggle.com/datasets/mdabbert/ultimate-ufc-dataset
# Dosya: ufc-master.csv -> proje kökündeki "veri" klasörüne konmalıdır:
#   230601028_ArdaKavas_BYM447/veri/ufc-master.csv
PROJE_KOKU = Path(__file__).resolve().parent.parent
VERI_YOLU = PROJE_KOKU / "veri" / "ufc-master.csv"


def veriyi_oku():
    if not VERI_YOLU.exists():
        raise FileNotFoundError(
            f"{VERI_YOLU} bulunamadı. Kaggle'dan ufc-master.csv dosyasını indirip "
            "proje kökündeki 'veri' klasörüne koyun.")
    return pd.read_csv(VERI_YOLU)


def yukle_ve_ayir(oranlar_dahil=False):
    df = veriyi_oku()

    # Hedefi ikili yap: Draw ve No Contest satırlarını çıkar
    df = df[df["Winner"].isin(["Red", "Blue"])].copy()

    # Sızıntı: dövüş bittikten sonra belli olan bilgiler
    sizinti = ["finish", "finish_details", "finish_round",
               "finish_round_time", "total_fight_time_secs"]
    # Kimlik ve ham tarih
    kimlik = ["R_fighter", "B_fighter", "location", "date"]
    # Ağırlık sınıfına özel seyrek rank sütunları
    seyrek_rank = [c for c in df.columns
                   if c.endswith("_rank")
                   and "match_weightclass" not in c
                   and "Pound-for-Pound" not in c
                   and c != "better_rank"]
    # Bahis oranları (ana modelden çıkarıldı, ek deneyde R_odds ve B_odds geri alınır)
    oranlar = ["R_odds", "B_odds", "R_ev", "B_ev",
               "r_dec_odds", "b_dec_odds", "r_sub_odds", "b_sub_odds",
               "r_ko_odds", "b_ko_odds"]

    # Ek deney için yalnızca R_odds ve B_odds geri alınabilir (diğer oranlar hep atılır)
    if oranlar_dahil:
        oranlar = [c for c in oranlar if c not in ("R_odds", "B_odds")]

    df_model = df.drop(columns=sizinti + kimlik + seyrek_rank + oranlar)

    # empty_arena: 2022 sonrası boşluklar "seyirci vardı" anlamına geliyor
    df_model["empty_arena"] = df_model["empty_arena"].fillna(0)

    y = (df_model["Winner"] == "Red").astype(int)   # 1 = Red kazandı
    X = df_model.drop(columns="Winner")

    return train_test_split(X, y, test_size=0.2, stratify=y,
                            random_state=RANDOM_STATE)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = yukle_ve_ayir()
    print("Train:", X_train.shape, "| Test:", X_test.shape)