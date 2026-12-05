import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

# Rank sütunlarındaki boşluk "sıralamada değil" demek (şampiyon = 0, sıralı = 1-15).
RANK_SUTUNLARI = ["R_match_weightclass_rank", "B_match_weightclass_rank",
                  "R_Pound-for-Pound_rank", "B_Pound-for-Pound_rank"]
SIRASIZ_DEGER = 16


def ozellik_ekle(X, debutan=True, dif_sutunlari=True):
    """Satır bazlı, veriden öğrenmeyen düzenlemeler (sızıntı riski yok)."""
    X = X.copy()
    # bool sütunları (title_bout) 0/1 yap
    bool_cols = X.select_dtypes("bool").columns
    X[bool_cols] = X[bool_cols].astype(int)
    if debutan:
        # UFC'de hiç galibiyeti/mağlubiyeti olmayan = ilk dövüşünü yapıyor
        X["R_debutan"] = ((X["R_wins"] + X["R_losses"]) == 0).astype(int)
        X["B_debutan"] = ((X["B_wins"] + X["B_losses"]) == 0).astype(int)
    if not dif_sutunlari:
        X = X.drop(columns=[c for c in X.columns if c.endswith("_dif")])
    return X


# ColumnTransformer'a hangi sütunların hangi gruba girdiğini söyleyen seçiciler
def _rank(X):
    return [c for c in RANK_SUTUNLARI if c in X.columns]

def _kategorik(X):
    return X.select_dtypes(exclude="number").columns.tolist()

def _sayisal(X):
    return [c for c in X.select_dtypes(include="number").columns
            if c not in RANK_SUTUNLARI]


def pipeline_olustur(model, olcekleme="robust", debutan=True, dif_sutunlari=True,
                     rank_doldurma="sirasiz", doldurma="medyan"):
    """Ön işleme + model tek zincir. Tüm istatistikler yalnızca eğitim verisinden öğrenilir.

    Ablasyon için parametreler:
      olcekleme     : "robust" ya da None (ölçekleme yok)
      debutan       : debütan göstergesi eklensin mi
      dif_sutunlari : *_dif sütunları kalsın mı
      rank_doldurma : "sirasiz" (boş rank = 16) ya da "medyan" (daha basit alternatif)
      doldurma      : "medyan" ya da "yok" (boşları doldurma; yalnızca NaN'ı kendisi
                      işleyen modellerde, ör. HistGradientBoosting, kullanılabilir)
    """
    olcekleyici = RobustScaler() if olcekleme == "robust" else "passthrough"

    if doldurma == "medyan":
        sayisal_adimlar = [("doldur", SimpleImputer(strategy="median")), ("olcekle", olcekleyici)]
    else:
        sayisal_adimlar = [("olcekle", olcekleyici)]
    sayisal_boru = Pipeline(sayisal_adimlar)

    if rank_doldurma == "sirasiz":
        rank_doldurucu = SimpleImputer(strategy="constant", fill_value=SIRASIZ_DEGER)
    else:
        rank_doldurucu = SimpleImputer(strategy="median")
    rank_boru = Pipeline([("doldur", rank_doldurucu), ("olcekle", olcekleyici)])
    kategorik_boru = Pipeline([
        ("doldur", SimpleImputer(strategy="constant", fill_value="bilinmiyor")),
        ("kodla", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])

    sutun_donusumu = ColumnTransformer([
        ("sayisal", sayisal_boru, _sayisal),
        ("rank", rank_boru, _rank),
        ("kategorik", kategorik_boru, _kategorik)])

    return Pipeline([
        ("ozellik", FunctionTransformer(
            ozellik_ekle, kw_args={"debutan": debutan, "dif_sutunlari": dif_sutunlari})),
        ("on_isleme", sutun_donusumu),
        ("model", model)])