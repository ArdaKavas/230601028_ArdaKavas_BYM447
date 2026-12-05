import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from veri_hazirla import yukle_ve_ayir, PROJE_KOKU

# Şekiller proje kökündeki "sekiller" klasörüne kaydedilir (yoksa oluşturulur)
SEKIL_KLASORU = PROJE_KOKU / "sekiller"
SEKIL_KLASORU.mkdir(exist_ok=True)

X_train, X_test, y_train, y_test = yukle_ve_ayir()   # EDA yalnızca train üzerinde
egitim = X_train.copy()
egitim["Winner"] = y_train                            # 1 = Red kazandı

# --- Şekil 1: Hedef dağılımı ---
plt.figure(figsize=(4, 3))
y_train.map({1: "Red", 0: "Blue"}).value_counts().plot(kind="bar", color=["#c0392b", "#2980b9"])
plt.title("Şekil 1: Hedef değişken dağılımı (train)")
plt.ylabel("Dövüş sayısı"); plt.xticks(rotation=0); plt.tight_layout()
plt.savefig(SEKIL_KLASORU / "sekil1_hedef.png", dpi=150); plt.close()

# --- Şekil 2: Eksik değer oranları ---
eksik = (X_train.isna().mean() * 100).sort_values(ascending=False)
eksik = eksik[eksik > 0]
print("Eksik değer oranları (%):\n", eksik.round(1))
plt.figure(figsize=(7, 5))
eksik.plot(kind="barh"); plt.gca().invert_yaxis()
plt.title("Şekil 2: Eksik değer oranları (train)"); plt.xlabel("%")
plt.tight_layout(); plt.savefig(SEKIL_KLASORU / "sekil2_eksik.png", dpi=150); plt.close()

# --- Tablo: sayısal özet ve aykırı değer oranları (IQR) ---
sayisal = X_train.select_dtypes(include="number")
ozet = sayisal.describe().T
q1, q3 = sayisal.quantile(.25), sayisal.quantile(.75)
iqr = q3 - q1
ozet["aykiri_%"] = (((sayisal < q1 - 1.5 * iqr) | (sayisal > q3 + 1.5 * iqr)).mean() * 100).round(1)
print(ozet[["mean", "min", "max", "aykiri_%"]].sort_values("aykiri_%", ascending=False).head(10))

# --- Şekil 3: Aykırı değer örnekleri ---
fig, ax = plt.subplots(1, 4, figsize=(12, 3))
for a, c in zip(ax, ["R_age", "R_Reach_cms", "R_total_rounds_fought", "R_avg_SIG_STR_landed"]):
    sns.boxplot(y=X_train[c], ax=a); a.set_title(c)
plt.suptitle("Şekil 3: Aykırı değer örnekleri"); plt.tight_layout()
plt.savefig(SEKIL_KLASORU / "sekil3_aykiri.png", dpi=150); plt.close()

# --- Kategorik değişkenler ve kazanma oranı ---
kategorik = X_train.select_dtypes(exclude="number").columns.tolist()
print("Kategorik sütunlar:", kategorik)
for c in ["weight_class", "gender", "R_Stance", "B_Stance", "better_rank"]:
    print(f"\n{c} -> Red kazanma oranı:\n", egitim.groupby(c)["Winner"].agg(["mean", "size"]).round(3))

# --- Şekil 4: Hedefle en ilişkili sayısal sütunlar ---
kor = sayisal.corrwith(y_train).dropna().sort_values(key=abs, ascending=False).head(15)
print("\nHedefle korelasyon (ilk 15):\n", kor.round(3))
plt.figure(figsize=(6, 5)); kor.iloc[::-1].plot(kind="barh")
plt.title("Şekil 4: Hedefle korelasyon (ilk 15)"); plt.tight_layout()
plt.savefig(SEKIL_KLASORU / "sekil4_korelasyon.png", dpi=150); plt.close()

# --- Debütan kontrolü (train üzerinde) ---
debut_r = (X_train["R_wins"] + X_train["R_losses"] == 0)
print("\nDebütan (kırmızı) oranı:", debut_r.mean().round(3),
      "| Red kazanma oranı debütan:", y_train[debut_r].mean().round(3),
      "| debütan değil:", y_train[~debut_r].mean().round(3))

# --- Ham ve fark sütunları arasındaki ilişki ---
print("\nreach_dif ile R_Reach_cms-B_Reach_cms korelasyonu:",
      X_train["reach_dif"].corr(X_train["R_Reach_cms"] - X_train["B_Reach_cms"]).round(3))