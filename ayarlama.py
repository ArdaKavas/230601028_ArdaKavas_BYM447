import json
import time
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

from veri_hazirla import yukle_ve_ayir, RANDOM_STATE, PROJE_KOKU
from on_isleme import pipeline_olustur
from degerlendirme import cv_degerlendir, cv_olustur

X_train, X_test, y_train, y_test = yukle_ve_ayir()   # test kümesine dokunmuyoruz

# Pipeline içindeki model parametreleri "model__" önekiyle yazılır
adaylar = {
    "Lojistik regresyon": (
        LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 10]}),
    "Random forest": (
        RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        {"model__max_depth": [4, 6, 10, None],
         "model__min_samples_leaf": [10, 30, 60]}),
    "Gradient boosting": (
        HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        {"model__learning_rate": [0.03, 0.05, 0.1],
         "model__max_depth": [2, 3, 4],
         "model__max_iter": [100, 200]}),
}

en_iyiler, ozetler = {}, []
for ad, (model, izgara) in adaylar.items():
    t0 = time.time()
    arama = GridSearchCV(pipeline_olustur(model), izgara, scoring="roc_auc",
                         cv=cv_olustur(), n_jobs=1, refit=False, return_train_score=True)
    arama.fit(X_train, y_train)
    en_iyi = arama.best_params_
    sonuc = pd.DataFrame(arama.cv_results_).sort_values("rank_test_score")
    print(f"\n{ad} — {len(sonuc)} kombinasyon, {time.time() - t0:.0f} sn")
    print(sonuc[["params", "mean_test_score", "std_test_score", "mean_train_score"]]
          .head(5).round(3).to_string(index=False))

    # En iyi ayarla üç metriği yeniden ölç (aynı CV katmanları)
    boru = pipeline_olustur(model).set_params(**en_iyi)
    s = cv_degerlendir(boru, X_train, y_train)
    en_iyiler[ad] = {k.replace("model__", ""): v for k, v in en_iyi.items()}
    ozetler.append({"model": ad, "en_iyi_parametreler": en_iyiler[ad], **s})

tablo = pd.DataFrame(ozetler).set_index("model")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", None)
print("\nAyarlanmış modeller:")
print(tablo[["roc_auc_val", "roc_auc_std", "accuracy_val", "f1_macro_val",
             "roc_auc_train"]].round(3))

sonuc_klasoru = PROJE_KOKU / "sonuclar"
sonuc_klasoru.mkdir(exist_ok=True)
tablo.round(4).to_csv(sonuc_klasoru / "ayarlama_sonuclari.csv")
with open(sonuc_klasoru / "en_iyi_parametreler.json", "w", encoding="utf-8") as f:
    json.dump(en_iyiler, f, ensure_ascii=False, indent=2)
print("\nEn iyi parametreler:", json.dumps(en_iyiler, ensure_ascii=False))