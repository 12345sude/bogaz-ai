import json
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import shape

POLIGON = ("Polygon", "MultiPolygon")


class HaritaKontrol:
    """Karaya oturma kuralı: kara alanı (LNDARE) ya da en derin değeri
    sig_su_m'yi geçmeyen derinlik alanı (DEPARE, DRVAL2 <= sig_su_m)."""

    def __init__(self, veri_klasoru, sig_su_m=10.0):
        veri = Path(veri_klasoru)
        harita = json.loads((veri / "statik_harita.geojson").read_text(encoding="utf-8"))
        kapsam = json.loads((veri / "harita_kapsami.geojson").read_text(encoding="utf-8"))

        kara, sig = [], []
        for f in harita["features"]:
            g, p = shape(f["geometry"]), f["properties"]
            if g.geom_type not in POLIGON:
                continue
            if p["nesne"] == "LNDARE":
                kara.append(g)
            elif p["nesne"] == "DEPARE" and p.get("DRVAL2") is not None and float(p["DRVAL2"]) <= sig_su_m:
                sig.append(g)

        self.kara = shapely.union_all(kara)
        self.sig_su = shapely.union_all(sig)
        self.kapsam = shapely.union_all([shape(f["geometry"]) for f in kapsam["features"]])
        self.sig_su_m = sig_su_m

        for g in (self.kara, self.sig_su, self.kapsam):
            if g.is_empty or not g.is_valid:
                raise ValueError("Harita geometrisi hatalı")
            shapely.prepare(g)

    def adim_kontrol(self, lat, lon):
        """İzdeki her adım (ardışık iki nokta arasındaki çizgi) için flags."""
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        seg = shapely.linestrings(np.stack([
            np.column_stack([lon[:-1], lat[:-1]]),
            np.column_stack([lon[1:], lat[1:]])], axis=1))
        kara = shapely.intersects(self.kara, seg)
        sig = shapely.intersects(self.sig_su, seg)
        return {
            "kara_ihlali": kara,
            "sig_su_ihlali": sig,
            "karaya_oturma": kara | sig,                       # puanlamada sayılan
            "kapsam_disi": ~shapely.covers(self.kapsam, seg),  # bilgi amaçlı
        }

    def karaya_oturma_adimi(self, lat, lon):
        """Puanlamada kullanılan sayı: yasak alana değen adım sayısı."""
        return int(self.adim_kontrol(lat, lon)["karaya_oturma"].sum())
