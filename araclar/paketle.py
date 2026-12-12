"""Teslim zip'ini kurar ve denetler.  python araclar/paketle.py <takim_adi> [--tekrarsiz]

Zip açılıp kod/ içindeki kaptan her finalde yeniden koşturulur, sonuç cikti/ ile karşılaştırılır.
"""
import re, shutil, subprocess, sys, tempfile, time, zipfile
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parent.parent
ad = sys.argv[1]
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_]*", ad):
    sys.exit("Takım adı yalnızca ASCII harf, rakam ve alt çizgi içerebilir, alt çizgiyle başlayamaz.")
sorun = []
finaller = sorted(p.stem for p in (KOK / "finaller").glob("*.json"))

dosya = {}
for f in finaller:
    for t in ("iz", "cpa"):
        dosya[f"cikti/{t}_{f}.csv"] = KOK / "cikti" / f"{t}_{f}.csv"
dosya["cikti/kontrol_raporu.txt"] = KOK / "cikti" / "kontrol_raporu.txt"
for p in (KOK / "kod").iterdir():
    if p.is_file():
        dosya[f"kod/{p.name}"] = p
for p in [KOK / "bogaz_ai_server.py", KOK / "bogaz_ai_istanbul_3d_simulator_v6.html", *(KOK / "yerel").rglob("*"), *(KOK / "araclar").glob("video_*")]:
    if p.is_file():
        dosya[f"kod/simulator/{p.relative_to(KOK).as_posix()}"] = p
videolar = list((KOK / "video").glob("*.mp4"))
for p in videolar:
    dosya[f"video/{p.name}"] = p
for p in (KOK / "sunum").iterdir():
    if p.suffix.lower() in (".pptx", ".pdf") and not p.name.startswith("~$"):
        dosya[f"sunum/{p.name}"] = p
for k, p in dosya.items():
    if not p.is_file() or p.stat().st_size == 0:
        sorun.append(f"eksik ya da boş: {k}")
if len(videolar) != 1:
    sorun.append(f"video/ içinde tek MP4 olmalı, {len(videolar)} var")
rapor = (KOK / "cikti" / "kontrol_raporu.txt").read_text(encoding="utf-8")
if "HATA" in rapor or any(f not in rapor for f in finaller):
    sorun.append("kontrol_raporu.txt hata içeriyor ya da bütün finalleri kapsamıyor")
if sorun:
    sys.exit("ZIP KURULMADI\n- " + "\n- ".join(sorun))

hedef = KOK / "teslim" / f"{ad}.zip"
hedef.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(hedef, "w", zipfile.ZIP_DEFLATED) as z:
    for k, p in sorted(dosya.items()):
        z.write(p, k)
print(f"{hedef}  {hedef.stat().st_size / 1e6:.1f} MB, {len(dosya)} dosya")

if "--tekrarsiz" not in sys.argv:
    g = Path(tempfile.mkdtemp(prefix="bogaz_tekrar_"))
    try:
        zipfile.ZipFile(hedef).extractall(g)
        for f in finaller:
            t = time.time()
            r = subprocess.run([sys.executable, "-B", str(g / "kod" / "calistir.py"), str(KOK / "finaller" / f"{f}.json"), str(g / "yeni")], cwd=g, capture_output=True, text=True)
            if r.returncode:
                print(f"{f}: KOD ÇALIŞMADI\n{r.stderr[-800:]}"); sorun.append(f); continue
            a, b = (pd.read_csv(g / k / f"iz_{f}.csv") for k in ("cikti", "yeni"))
            fark = max((a[k] - b[k]).abs().max() for k in ("lat", "lon")) if len(a) == len(b) else float("inf")
            cpa = (g / "cikti" / f"cpa_{f}.csv").read_bytes() == (g / "yeni" / f"cpa_{f}.csv").read_bytes()
            iyi = fark <= 1e-6 and cpa and time.time() - t < 600
            print(f"{f}: {'TAMAM' if iyi else 'FARKLI'}  {len(a)} adım, en büyük fark {fark:.1e} derece, CPA {'aynı' if cpa else 'farklı'}, {time.time() - t:.0f} sn")
            if not iyi:
                sorun.append(f)
    finally:
        shutil.rmtree(g, ignore_errors=True)
print("PAKET HAZIR" if not sorun else "SORUNLU: " + ", ".join(sorun))
sys.exit(bool(sorun))
