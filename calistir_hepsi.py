import subprocess
import sys
import time
from pathlib import Path

PROJE_KOKU = Path(__file__).resolve().parent
KODLAR = PROJE_KOKU / "kodlar"
ADIMLAR = ["eda.py", "modelleme.py", "ayarlama.py", "ablasyon.py", "ogrenme_egrileri.py",
           "final_test.py", "hata_analizi.py", "bahis_orani_deneyi.py"]

for dosya in ADIMLAR:
    print(f"\n{'=' * 70}\n>>> {dosya}\n{'=' * 70}", flush=True)
    t0 = time.time()
    subprocess.run([sys.executable, dosya], cwd=KODLAR, check=True)
    print(f"[{dosya} tamamlandı: {time.time() - t0:.0f} sn]")
print("\nTüm adımlar tamamlandı. Şekiller: sekiller/, tablolar: sonuclar/")