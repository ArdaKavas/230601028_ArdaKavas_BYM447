import json
import warnings
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from veri_hazirla import yukle_ve_ayir, RANDOM_STATE, PROJE_KOKU
from on_isleme import pipeline_olustur

warnings.filterwarnings("ignore", category=ConvergenceWarning)

X_train, X_test, y_train, y_test = yukle_ve_ayir()   # test kümesi kullanılmıyor

with open(PROJE_KOKU / "sonuclar" / "en_iyi_parametreler.json", encoding="utf-8") as f:
    TUM_PARAMETRELER = json.load(f)

# Tüm denemelerde aynı model, aynı hiperparametre, aynı CV katmanları (5 kat x 3 tekrar)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
AVG = [c for c in X_train.columns if "_avg_" in c]


def fold_aucleri(boru, satir_sil=False):
    aucler = []
    for tr, va in cv.split(X_train, y_train):
        Xtr, ytr = X_train.iloc[tr], y_train.iloc[tr]
        if satir_sil:   # yalnızca eğitim katmanından eksik değerli satırları at
            tam = Xtr[AVG].notna().all(axis=1)
            Xtr, ytr = Xtr[tam], ytr[tam]
        m = clone(boru).fit(Xtr, ytr)
        aucler.append(roc_auc_score(y_train.iloc[va], m.predict_proba(X_train.iloc[va])[:, 1]))
    return np.array(aucler)


def ablasyon_calistir(model_adi):
    en_iyi = TUM_PARAMETRELER[model_adi]
    if model_adi == "Gradient boosting":
        model = HistGradientBoostingClassifier(random_state=RANDOM_STATE, **en_iyi)
    else:
        model = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, **en_iyi)

    denemeler = {
        "Tam pipeline (referans)": dict(),
        "Ölçekleme yok": dict(olcekleme=None),
        "Debütan göstergesi yok": dict(debutan=False),
        "*_dif sütunları yok": dict(dif_sutunlari=False),
        "Rank boşluğu: 16 yerine medyan": dict(rank_doldurma="medyan"),
    }
    if model_adi == "Gradient boosting":   # yalnızca NaN'ı kendisi işleyen modelde mümkün
        denemeler["avg_* boşları doldurulmadı (NaN'ı model işler)"] = dict(doldurma="yok")

    sonuclar = {ad: fold_aucleri(pipeline_olustur(model, **kw)) for ad, kw in denemeler.items()}
    sonuclar["avg_* eksikli eğitim satırları silindi"] = fold_aucleri(
        pipeline_olustur(model), satir_sil=True)

    referans = sonuclar["Tam pipeline (referans)"]
    satirlar = []
    for ad, a in sonuclar.items():
        fark = a - referans
        satirlar.append({"deneme": ad, "AUC": a.mean(), "fark": fark.mean(),
                         "fark_std_hata": fark.std(ddof=1) / np.sqrt(len(fark))})
    tablo = pd.DataFrame(satirlar).set_index("deneme")
    pd.set_option("display.width", 200)
    print(f"\nAblasyon — {model_adi} ({len(referans)} CV katmanı, ölçüt: ROC-AUC)")
    print(tablo.round(4))

    (PROJE_KOKU / "sonuclar").mkdir(exist_ok=True)
    tablo.round(4).to_csv(
        PROJE_KOKU / "sonuclar" / f"ablasyon_{model_adi.replace(' ', '_')}.csv")


for ad in ("Gradient boosting", "Lojistik regresyon"):
    ablasyon_calistir(ad)