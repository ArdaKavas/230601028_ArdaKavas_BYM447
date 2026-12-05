import time
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from veri_hazirla import yukle_ve_ayir, RANDOM_STATE, PROJE_KOKU
from on_isleme import pipeline_olustur
from degerlendirme import cv_degerlendir

X_train, X_test, y_train, y_test = yukle_ve_ayir()   # test kümesine burada dokunmuyoruz

# Başlangıç hiperparametreleri (henüz ayarlanmadı; en iyi model seçilince ayarlanacak)
modeller = {
    "Referans: hep çoğunluk sınıfı": DummyClassifier(strategy="prior"),
    "Lojistik regresyon": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "k-NN (k=25)": KNeighborsClassifier(n_neighbors=25),
    "Karar ağacı (derinlik=4)": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
    "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                            random_state=RANDOM_STATE, n_jobs=-1),
    "Gradient boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150,
                                                        max_depth=3, random_state=RANDOM_STATE),
}

satirlar = []
for ad, model in modeller.items():
    t0 = time.time()
    s = cv_degerlendir(pipeline_olustur(model), X_train, y_train)
    s["sure_sn"] = time.time() - t0
    satirlar.append({"model": ad, **s})
    print(f"{ad}: bitti ({s['sure_sn']:.0f} sn)")

tablo = pd.DataFrame(satirlar).set_index("model")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", None)
print(tablo[["roc_auc_val", "roc_auc_std", "accuracy_val", "f1_macro_val",
             "roc_auc_train", "accuracy_train"]].round(3))

sonuc_klasoru = PROJE_KOKU / "sonuclar"
sonuc_klasoru.mkdir(exist_ok=True)
tablo.round(4).to_csv(sonuc_klasoru / "model_karsilastirma.csv")