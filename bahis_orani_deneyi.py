"""Ek deney: bahis oranları (R_odds, B_odds) eklenince model başarısı nasıl değişiyor?
Yalnızca eğitim kümesinde, aynı CV katmanlarıyla ve eşleştirilmiş farkla ölçülür (test kullanılmaz)."""
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from veri_hazirla import yukle_ve_ayir, RANDOM_STATE, PROJE_KOKU
from on_isleme import pipeline_olustur

X_oransiz, _, y_train, _ = yukle_ve_ayir()
X_oranli, _, y_train2, _ = yukle_ve_ayir(oranlar_dahil=True)
assert (y_train.index == y_train2.index).all()          # aynı satırlar, aynı ayrım

with open(PROJE_KOKU / "sonuclar" / "en_iyi_parametreler.json", encoding="utf-8") as f:
    parametreler = json.load(f)
modeller = {
    "Gradient boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE,
                                                        **parametreler["Gradient boosting"]),
    "Lojistik regresyon": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE,
                                             **parametreler["Lojistik regresyon"]),
}
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)


def fold_aucleri(boru, X):
    return np.array([
        roc_auc_score(y_train.iloc[va],
                      clone(boru).fit(X.iloc[tr], y_train.iloc[tr]).predict_proba(X.iloc[va])[:, 1])
        for tr, va in cv.split(X, y_train)])


satirlar = []
for ad, model in modeller.items():
    a0 = fold_aucleri(pipeline_olustur(model), X_oransiz)
    a1 = fold_aucleri(pipeline_olustur(model), X_oranli)
    fark = a1 - a0
    satirlar.append({"model": ad, "AUC_oransiz": a0.mean(), "AUC_oranli": a1.mean(),
                     "fark": fark.mean(), "fark_std_hata": fark.std(ddof=1) / np.sqrt(len(fark))})
tablo = pd.DataFrame(satirlar).set_index("model")
pd.set_option("display.width", 200)
print("Bahis oranları ek deneyi (15 CV katmanı, ölçüt: ROC-AUC)")
print(tablo.round(4))
tablo.round(4).to_csv(PROJE_KOKU / "sonuclar" / "bahis_orani_deneyi.csv")