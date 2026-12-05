"""Final modelin test kümesindeki hatalarının analizi (final_test.py çalıştırıldıktan sonra)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from veri_hazirla import yukle_ve_ayir, PROJE_KOKU

X_train, X_test, y_train, y_test = yukle_ve_ayir()
SEKIL_KLASORU = PROJE_KOKU / "sekiller"; SEKIL_KLASORU.mkdir(exist_ok=True)
SONUC_KLASORU = PROJE_KOKU / "sonuclar"

t = pd.read_csv(SONUC_KLASORU / "test_tahminleri.csv", index_col=0)
d = X_test.join(t)                                     # özellikler + gerçek + tahmin
d["hata"] = (d["gercek"] != d["tahmin"]).astype(int)
d["hata_turu"] = np.where(d["hata"] == 0, "doğru",
                  np.where(d["tahmin"] == 1, "Blue'yu Red sandı", "Red'i Blue sandı"))
d["R_debutan"] = ((d["R_wins"] + d["R_losses"]) == 0)
d["B_debutan"] = ((d["B_wins"] + d["B_losses"]) == 0)
d["yas_farki"] = d["R_age"] - d["B_age"]
d["guven"] = (d["olasilik_red"] - 0.5).abs()
d["R_rank_var"] = d["R_match_weightclass_rank"].notna()
d["B_rank_var"] = d["B_match_weightclass_rank"].notna()

genel = d["hata"].mean()
print(f"Genel hata oranı: {genel:.3f}  ({d['hata'].sum()} / {len(d)})")
print("\nHata türleri:\n", d["hata_turu"].value_counts().to_string())


def grup_hatasi(sutun, etiket=None, min_n=30):
    g = d.groupby(sutun, observed=True)["hata"].agg(hata_orani="mean", n="size").round(3)
    g = g[g["n"] >= min_n]
    print(f"\n--- {etiket or sutun} bazında hata oranı (genel {genel:.3f}) ---")
    print(g.to_string())
    return g


# 1) Model güveni ile hata ilişkisi
d["guven_grubu"] = pd.cut(d["guven"], [0, 0.05, 0.10, 0.15, 0.20, 0.5],
                          labels=["0-0,05", "0,05-0,10", "0,10-0,15", "0,15-0,20", ">0,20"],
                          include_lowest=True)
g_guven = grup_hatasi("guven_grubu", "Model güveni |P(Red) − 0,5|")

# 2) Segmentler
grup_hatasi("weight_class", "Ağırlık sınıfı")
grup_hatasi("gender", "Cinsiyet")
grup_hatasi("title_bout", "Unvan maçı")
grup_hatasi("no_of_rounds", "Raunt sayısı")
grup_hatasi("R_debutan", "Kırmızı köşe debütan mı")
grup_hatasi("B_debutan", "Mavi köşe debütan mı")
grup_hatasi("R_rank_var", "Kırmızı köşe sıralamada mı")
grup_hatasi("B_rank_var", "Mavi köşe sıralamada mı")
d["yas_farki_grubu"] = pd.cut(d["yas_farki"], [-30, -5, -2, 2, 5, 30])
grup_hatasi("yas_farki_grubu", "Yaş farkı (Red − Blue)")
d["tecrube_farki"] = pd.cut(d["R_total_rounds_fought"] - d["B_total_rounds_fought"],
                            [-500, -30, -10, 10, 30, 500])
grup_hatasi("tecrube_farki", "Toplam raunt farkı (Red − Blue)")

# 3) Yanlış ve doğru tahmin edilenlerin sayısal özelliklerinin karşılaştırması
sayisal = X_test.select_dtypes("number").columns
yanlis, dogru = d[d["hata"] == 1], d[d["hata"] == 0]
fark = ((yanlis[sayisal].mean() - dogru[sayisal].mean()) / d[sayisal].std()).dropna()
print("\n--- Yanlış ve doğru tahminlerin standartlaştırılmış ortalama farkı (en büyük 10) ---")
print(pd.DataFrame({"yanlis_ort": yanlis[fark.index].mean(), "dogru_ort": dogru[fark.index].mean(),
                    "std_fark": fark}).loc[fark.abs().sort_values(ascending=False).index[:10]].round(3))

# 4) Hata türüne göre ortalama özellikler (neden Blue'yu Red sanıyor?)
print("\n--- Hata türüne göre ortalamalar ---")
print(d.groupby("hata_turu")[["R_age", "B_age", "age_dif", "win_dif", "olasilik_red"]].mean().round(3))

# Şekil 9: model güveni arttıkça doğruluk artıyor mu?
plt.figure(figsize=(6, 4))
(1 - g_guven["hata_orani"]).plot(kind="bar", color="#2980b9", label="Doğruluk")
plt.axhline(1 - genel, color="gray", ls="--", label=f"Genel doğruluk ({1 - genel:.3f})")
for i, (a, n) in enumerate(zip(1 - g_guven["hata_orani"], g_guven["n"])):
    plt.text(i, a + 0.005, f"n={n}", ha="center", fontsize=8)
plt.ylim(0.4, 0.9); plt.xticks(rotation=0)
plt.xlabel("Model güveni |P(Red) − 0,5|"); plt.ylabel("Doğruluk"); plt.legend()
plt.title("Şekil 9: Model güvenine göre doğruluk (test)")
plt.tight_layout(); plt.savefig(SEKIL_KLASORU / "sekil9_guven_dogruluk.png", dpi=150); plt.close()