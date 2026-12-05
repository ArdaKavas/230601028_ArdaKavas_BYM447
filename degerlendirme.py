import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from veri_hazirla import RANDOM_STATE

METRIKLER = {"roc_auc": "roc_auc", "accuracy": "accuracy", "f1_macro": "f1_macro"}


def cv_degerlendir(model, X, y, n_katman=5):
    """Yalnızca eğitim verisi üzerinde, 5 katlı stratified çapraz doğrulama."""
    cv = StratifiedKFold(n_splits=n_katman, shuffle=True, random_state=RANDOM_STATE)
    sonuc = cross_validate(model, X, y, cv=cv, scoring=METRIKLER,
                           return_train_score=True, n_jobs=1)
    ozet = {}
    for m in METRIKLER:
        ozet[f"{m}_val"] = sonuc[f"test_{m}"].mean()
        ozet[f"{m}_std"] = sonuc[f"test_{m}"].std()
        ozet[f"{m}_train"] = sonuc[f"train_{m}"].mean()
    return ozet

def cv_olustur(n_katman=5):
    """Tüm aşamalarda aynı katmanlar kullanılsın diye tek yerde tanımlı CV."""
    return StratifiedKFold(n_splits=n_katman, shuffle=True, random_state=RANDOM_STATE)