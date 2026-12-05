"""Final modelin test kümesinde TEK KEZ değerlendirilmesi.
Model seçimi ve ayarı yalnızca eğitim kümesindeki CV ile yapıldı; test burada ilk kez kullanılır."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score, roc_auc_score)

from veri_hazirla import yukle_ve_ayir, RANDOM_STATE, PROJE_KOKU
from on_isleme import pipeline_olustur

X_train, X_test, y_train, y_test = yukle_ve_ayir()

SEKIL_KLASORU = PROJE_KOKU / "sekiller"; SEKIL_KLASORU.mkdir(exist_ok=True)
SONUC_KLASORU = PROJE_KOKU / "sonuclar"; SONUC_KLASORU.mkdir(exist_ok=True)

with open(SONUC_KLASORU / "en_iyi_parametreler.json", encoding="utf-8") as f:
    en_iyi = json.load(f)["Gradient boosting"]

# Final model: eğitim kümesinin tamamında eğitilir
final = pipeline_olustur(HistGradientBoostingClassifier(random_state=RANDOM_STATE, **en_iyi))
final.fit(X_train, y_train)
proba = final.predict_proba(X_test)[:, 1]
tahmin = (proba >= 0.5).astype(int)

# Karşılaştırma için aynı test kümesinde "hep çoğunluk sınıfı" referansı
referans = pipeline_olustur(DummyClassifier(strategy="prior")).fit(X_train, y_train)

# AUC için bootstrap ile %95 güven aralığı (test kümesindeki belirsizliği görmek için)
rng = np.random.default_rng(RANDOM_STATE)
y_arr = y_test.to_numpy()
aucler = []
for _ in range(1000):
    i = rng.integers(0, len(y_arr), len(y_arr))
    if len(np.unique(y_arr[i])) == 2:
        aucler.append(roc_auc_score(y_arr[i], proba[i]))
alt, ust = np.percentile(aucler, [2.5, 97.5])

sonuc = pd.DataFrame({
    "metrik": ["ROC-AUC", "Accuracy", "Macro F1"],
    "final_model": [roc_auc_score(y_test, proba), accuracy_score(y_test, tahmin),
                    f1_score(y_test, tahmin, average="macro")],
    "referans_model": [0.5, accuracy_score(y_test, referans.predict(X_test)),
                       f1_score(y_test, referans.predict(X_test), average="macro")]})
print("TEST KÜMESİ SONUÇLARI (n =", len(y_test), ")")
print(sonuc.round(3).to_string(index=False))
print(f"ROC-AUC %95 güven aralığı (bootstrap): [{alt:.3f}, {ust:.3f}]")
print("\nSınıf bazında rapor (0 = Blue kazandı, 1 = Red kazandı):")
print(classification_report(y_test, tahmin, target_names=["Blue", "Red"], digits=3))
cm = confusion_matrix(y_test, tahmin)
print("Karışıklık matrisi [satır = gerçek, sütun = tahmin; Blue, Red]:\n", cm)
sonuc.round(4).to_csv(SONUC_KLASORU / "test_sonuclari.csv", index=False)

# Şekil 7: karışıklık matrisi
fig, ax = plt.subplots(figsize=(4.6, 4))
ConfusionMatrixDisplay(cm, display_labels=["Blue", "Red"]).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek")
ax.set_title("Şekil 5: Test kümesi karışıklık matrisi")
plt.tight_layout(); plt.savefig(SEKIL_KLASORU / "sekil5_karisiklik_matrisi.png", dpi=150); plt.close()

# Şekil 8: ROC eğrisi
fig, ax = plt.subplots(figsize=(5, 4.2))
RocCurveDisplay.from_predictions(y_test, proba, ax=ax, name="Gradient boosting")
ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Rastgele (AUC = 0,5)")
ax.set_xlabel("Yanlış pozitif oranı"); ax.set_ylabel("Doğru pozitif oranı (duyarlılık)")
ax.set_title("Şekil 6: Test kümesi ROC eğrisi"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(SEKIL_KLASORU / "sekil6_roc.png", dpi=150); plt.close()

pd.DataFrame({"gercek": y_test, "olasilik_red": proba, "tahmin": tahmin},
             index=X_test.index).to_csv(SONUC_KLASORU / "test_tahminleri.csv")