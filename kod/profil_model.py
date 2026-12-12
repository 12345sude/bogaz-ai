"""
Profil modeli: tankerin ölçülerinden ve giriş durumundan, Boğaz boyunca (s) izleyeceği
yanal konumu e(s) ve hızı v(s) tahmin eder. Ridge regresyonu, çok çıktılı.

Neden gerekli: bogaz_ai_captain.pkl bir sonraki AIS kaydına (yaklaşık 10 sn) kadarki küçük
rota farkını öğrenir. Kapalı döngüde bu farkların hatası birikir ve gemi kanaldan çıkar.
Bu model mutlak hedef verdiği için birikmeyi önler.

Eğitim (paketin kök klasöründe):  python kod/profil_model.py
Açık senaryoların üç geçişi eğitime alınmaz; açık senaryo sonuçları bu modelin görmediği veridir.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))
from bogaz import Eksen  # noqa: E402

IZGARA = np.arange(1900.0, 29100.0, 100.0)   # eksen boyunca hedef noktaları (m)
ALFA = 10.0                                  # Ridge düzenlileştirme katsayısı
OZELLIKLER = ["length_m", "beam_m", "draft_m", "e0", "rota_farki0", "sog0", "sog_gecmis_ort",
              "sog_gecmis_degisim", "e_gecmis_degisim", "e0_kare", "kisa_gemi", "uzun_gemi",
              "sog_gecmis_kare"]


def aci(a, b):
    return (np.asarray(a, float) - b + 180.0) % 360.0 - 180.0


def ozellik(eksen, gemi, bas, gecmis):
    """Giriş anında bilinenlerden özellik vektörü. gecmis: ts, lat, lon, sog (girişten önceki 300 sn)."""
    _, e0, yon = eksen.s_e(bas["lat"], bas["lon"])
    e0, yon, sog0 = float(e0[0]), float(yon[0]), float(bas["sog"])
    ort, d_sog, d_e = sog0, 0.0, 0.0
    g = pd.DataFrame(gecmis)
    if len(g):
        g = g[(g["lat"].abs() <= 90) & (g["lon"].abs() <= 180)].sort_values("ts", kind="mergesort")
        hiz = pd.to_numeric(g["sog"], errors="coerce")
        hiz = hiz[hiz < 102.2]
        if len(hiz):
            ort, d_sog = float(hiz.mean()), sog0 - float(hiz.iloc[0])
        if len(g) > 2:
            d_e = e0 - float(eksen.s_e(g["lat"].iloc[0], g["lon"].iloc[0])[1][0])
    olcu = [np.nan if gemi.get(k) is None else float(gemi[k]) for k in ("length_m", "beam_m", "draft_m")]
    return np.array(olcu + [e0, float(aci(bas["cog"], yon)), sog0, ort, d_sog, d_e, e0 ** 2 / 100.0,
                            float(olcu[0] < 120), float(olcu[0] > 200), ort ** 2])


class ProfilModeli:
    def __init__(self, paket):
        self.p = paket

    def tahmin(self, x, s):
        """Verilen s noktalarında (e hedefi m, hız hedefi kn)."""
        p = self.p
        z = np.clip((np.where(np.isnan(x), p["medyan"], x) - p["ort"]) / p["std"], -3.0, 3.0)
        e = z @ p["e_kat"] + p["e_sabit"]
        v = z @ p["v_kat"] + p["v_sabit"]
        return np.interp(s, IZGARA, e), np.interp(s, IZGARA, v)


def uydur(X, E, V):
    medyan = np.nanmedian(X, axis=0)
    X = np.where(np.isnan(X), medyan, X)
    ort, std = X.mean(0), X.std(0) + 1e-9
    Z = (X - ort) / std
    A = Z.T @ Z + ALFA * np.eye(Z.shape[1])
    kat = lambda Y: np.linalg.solve(A, Z.T @ (Y - Y.mean(0)))  # noqa: E731
    return {"medyan": medyan, "ort": ort, "std": std, "e_kat": kat(E), "e_sabit": E.mean(0),
            "v_kat": kat(V), "v_sabit": V.mean(0), "ozellikler": OZELLIKLER}


def veri_hazirla(veri, senaryolar):
    eksen = Eksen(veri / "eksen.csv")
    kat = pd.read_csv(veri / "gecis_katalogu.csv", dtype={"passage_id": str})
    kat = kat[kat["egitime_uygun"] & ~kat["veri_hatasi"]].set_index("passage_id")
    acik = [json.loads(p.read_text(encoding="utf-8"))["t0_ts"] for p in sorted(senaryolar.glob("acik_*.json"))]
    kat = kat[~kat["giris_ts"].isin(acik)]
    kayit = pd.read_csv(veri / "kesilmis_gecisler.csv", dtype={"passage_id": str})
    kayit = kayit[(kayit["lat"].abs() <= 90) & (kayit["lon"].abs() <= 180) & kayit["passage_id"].isin(kat.index)]
    X, E, V, gemi = [], [], [], []
    for pid, g in kayit.groupby("passage_id"):
        g = g.sort_values("ts", kind="mergesort").drop_duplicates("ts", keep="last").copy()
        g["sog"] = g["sog"].where(g["sog"] < 102.2).interpolate(limit_direction="both")
        g["cog"] = g["cog"].where(g["cog"] < 360.0).ffill().bfill()
        iz = g[g["phase"] == "gecis"]
        if len(iz) < 50:
            continue
        s, e, _ = eksen.s_e(iz["lat"].values, iz["lon"].values)
        s = np.maximum.accumulate(s)
        ilk = np.r_[True, np.diff(s) > 0]
        m = kat.loc[pid]
        X.append(ozellik(eksen, m, iz.iloc[0], g[(g["relative_ts"] < 0) & (g["relative_ts"] >= -310)]))
        E.append(np.interp(IZGARA, s[ilk], e[ilk]))
        V.append(np.interp(IZGARA, s[ilk], iz["sog"].values[ilk]))
        gemi.append(m["track_id"])
    return np.array(X), np.array(E), np.array(V), np.array(gemi)


def egit(kok):
    from sklearn.model_selection import GroupKFold
    X, E, V, gemi = veri_hazirla(kok / "veri", kok / "senaryolar")
    e_h, v_h = np.zeros_like(E), np.zeros_like(V)
    for a, b in GroupKFold(8).split(X, groups=gemi):      # aynı gemi iki tarafa birden düşmez
        m = ProfilModeli(uydur(X[a], E[a], V[a]))
        for i in b:
            e_h[i], v_h[i] = m.tahmin(X[i], IZGARA)
    print(f"{len(X)} geçiş, gemiye göre ayrık 8 kat: yol {np.abs(e_h - E).mean():.1f} m, hız {np.abs(v_h - V).mean():.3f} kn"
          f" | eksen + 9,1 kn: yol {np.abs(E).mean():.1f} m, hız {np.abs(V - 9.1).mean():.3f} kn")
    joblib.dump(uydur(X, E, V), KOK / "kaptan_profil.pkl")
    print(f"Kaydedildi: {KOK / 'kaptan_profil.pkl'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    egit(KOK.parent)
