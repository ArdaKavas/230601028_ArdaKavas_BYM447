import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import learning_curve, validation_curve

from veri_hazirla import yukle_ve_ayir, RANDOM_STATE, PROJE_KOKU
from on_isleme import pipeline_olustur
from degerlendirme import cv_olustur

X_train, X_test, y_train, y_test = yukle_ve_ayir()   # test kümesi kullanılmıyor

SEKIL_KLASORU = PROJE_KOKU / "sekiller"
SEKIL_KLASORU.mkdir(exist_ok=True)
SONUC_KLASORU = PROJE_KOKU / "sonuclar"
SONUC_KLASORU.mkdir(exist_ok=True)

with open(SONUC_KLASORU / "en_iyi_parametreler.json", encoding="utf-8") as f:
    en_iyi = json.load(f)["Gradient boosting"]
model = HistGradientBoostingClassifier(random_state=RANDOM_STATE, **en_iyi)
boru = pipeline_olustur(model)


def egri_ciz(x, egitim, dogrulama, xlabel, baslik, dosya, x_etiketleri=None):
    """Eğitim ve doğrulama skorunu (ortalama ± std) aynı grafikte çizer."""
    plt.figure(figsize=(6.5, 4.2))
    for skor, ad, renk in [(egitim, "Eğitim", "#c0392b"), (dogrulama, "Doğrulama (CV)", "#2980b9")]:
        ort, std = skor.mean(axis=1), skor.std(axis=1)
        plt.plot(x, ort, "o-", color=renk, label=ad)
        plt.fill_between(x, ort - std, ort + std, color=renk, alpha=0.15)
    if x_etiketleri is not None:
        plt.xticks(x, x_etiketleri)
    plt.xlabel(xlabel); plt.ylabel("ROC-AUC"); plt.title(baslik)
    plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(SEKIL_KLASORU / dosya, dpi=150); plt.close()


# --- Şekil 7: Öğrenme eğrisi (eğitim verisinin %10, %25, %50, %75, %100'ü) ---
oranlar = [0.10, 0.25, 0.50, 0.75, 1.0]
sonuc = learning_curve(
    boru, X_train, y_train, train_sizes=oranlar, cv=cv_olustur(),
    scoring="roc_auc", n_jobs=1, shuffle=True, random_state=RANDOM_STATE)
boyutlar, egitim, dogrulama = sonuc[0], sonuc[1], sonuc[2]
egri_ciz(boyutlar, egitim, dogrulama, "Eğitim örneği sayısı",
         "Şekil 7: Öğrenme eğrisi (gradient boosting)", "sekil7_ogrenme_egrisi.png")
tablo = pd.DataFrame({"oran": oranlar, "egitim_ornek": boyutlar,
                      "egitim_auc": egitim.mean(axis=1), "dogrulama_auc": dogrulama.mean(axis=1),
                      "dogrulama_std": dogrulama.std(axis=1)})
print("Öğrenme eğrisi:\n", tablo.round(3).to_string(index=False))
tablo.round(4).to_csv(SONUC_KLASORU / "ogrenme_egrisi.csv", index=False)

# --- Şekil 8: Doğrulama eğrisi (karmaşıklık hiperparametresi: ağaç derinliği) ---
derinlikler = [1, 2, 3, 4, 5, 6, 8, 10]
egitim_v, dogrulama_v = validation_curve(
    boru, X_train, y_train, param_name="model__max_depth", param_range=derinlikler,
    cv=cv_olustur(), scoring="roc_auc", n_jobs=1)
egri_ciz(np.arange(len(derinlikler)), egitim_v, dogrulama_v, "Ağaç derinliği (max_depth)",
         "Şekil 8: Doğrulama eğrisi (gradient boosting)", "sekil8_dogrulama_egrisi.png",
         x_etiketleri=derinlikler)
tablo_v = pd.DataFrame({"max_depth": derinlikler, "egitim_auc": egitim_v.mean(axis=1),
                        "dogrulama_auc": dogrulama_v.mean(axis=1),
                        "dogrulama_std": dogrulama_v.std(axis=1)})
print("\nDoğrulama eğrisi:\n", tablo_v.round(3).to_string(index=False))
tablo_v.round(4).to_csv(SONUC_KLASORU / "dogrulama_egrisi.csv", index=False)