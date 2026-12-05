# 230601028_ArdaKavas_BYM447
# BYM 447 Dönem Projesi: UFC Maç Sonucu Tahmini

Dövüş öncesi bilgilerle UFC dövüşlerinin sonucunu (Red / Blue) tahmin eden uçtan uca bir sınıflandırma çalışması.

## Veri seti
Kaggle: Ultimate UFC Dataset (mdabbert)
https://www.kaggle.com/datasets/mdabbert/ultimate-ufc-dataset

`ufc-master.csv` dosyasını indirip proje kökündeki `veri/` klasörüne koyun:
`veri/ufc-master.csv`

## Kurulum ve çalıştırma

pip install -r requirements.txt
python calistir_hepsi.py

Tüm analizler sırayla çalışır (birkaç dakika). Şekiller `sekiller/`, tablolar `sonuclar/` klasörüne yazılır.
Rastgelelik tüm dosyalarda `random_state=42` ile sabitlenmiştir.

## Dosyalar (kodlar/)
veri_hazirla.py, on_isleme.py, degerlendirme.py, eda.py, modelleme.py, ayarlama.py,
ablasyon.py, ogrenme_egrileri.py, final_test.py, hata_analizi.py, bahis_orani_deneyi.py