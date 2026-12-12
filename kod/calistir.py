"""
BOĞAZ-AI Teslim Kaptanı

    python calistir.py <senaryo.json> <cikti_klasoru>

Her 30 sn'lik adımda karar:
  1. Profil modeli (kaptan_profil.pkl) geminin ilerideki yanal konumunu ve hızını tahmin eder.
  2. bogaz_ai_captain.pkl yaklaşık 10 sn aralıklı kayıtlarla eğitildiği için 30 sn'lik adımda art arda
     3 kez (3 x 10 sn) çalıştırılır, önerdiği rota PKL_AGIRLIK ile karara katılır.
  3. Güvenlik kalkanı (50 m kuralı ve gemilerin gövde boyları) kararı UFUK_ADIM adım ileri sarar. Karaya oturma ya da yakın geçiş görünüyorsa
     modelin kararına en yakın güvenli seçeneğe geçer.
Trafikten yalnızca ts <= T olan kayıtlar kullanılır. CPA/TCPA kurallar belgesi 8.4'e göre hesaplanır.
"""
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shapely
from pyproj import Geod, Transformer

KOK = Path(__file__).resolve().parent
sys.path[:0] = [str(KOK), str(KOK.parent / "kod")]

from bogaz import Eksen, ilerlet, xy  # noqa: E402
from bogaz_ai_train_and_predict import extract_traffic_features_at_step  # noqa: E402
from harita_kontrol import HaritaKontrol  # noqa: E402
from profil_model import ProfilModeli, aci, ozellik  # noqa: E402

R_DUNYA, NM, KNOT = 6371008.8, 1852.0, 1852.0 / 3600.0
GECERSIZ_SOG, GECERSIZ_COG = 102.2, 360.0

ILERI_BAKIS_M = 500.0     # hedef noktanın eksen boyunca uzaklığı (300 m gerçek tankerden sık dümen oynatıyordu)
PKL_ADIM_SN = 10.0        # bogaz_ai_captain.pkl'nin eğitildiği kayıt aralığı
PKL_AGIRLIK = 0.4         # .pkl rota önerisinin payı (geçmiş geçişlerde kapalı döngüyle seçildi)

UFUK_ADIM = 6             # kalkan ufku: 6 x 30 sn = 3 dk
ARA_SN = 15.0             # trafik mesafesi adım içinde de denetlenir
YAKIN_M = 60.0            # çarpışma sayılan 50 m + pay
GOVDE_PAYI_M = 5.0        # iki gövde arasında istenen açıklık; None: yalnız merkez uzaklığı
GOVDE_AGIRLIK = 0.3       # gövde temasının, 50 m kuralına göre ağırlığı
RISK_AGIRLIK = 40.0       # toplam çarpışma olasılığının maliyeti; 100 m yana kayma = 1
RISK_ESIK = 0.005         # bunun altında model kararı aynen uygulanır
RISK_SONUM_SN = 60.0      # uzak gelecekteki riskin ağırlığı bu süreyle azalır (sonra da kaçınılabilir)
KIYI_PAYI_M = 30.0        # yasak alana istenen en az uzaklık
KAYMALAR = np.array([0, 50, -50, 100, -100, 150, -150, 200, -200, 275, -275, 350, -350], float)
HIZ_FARKLARI = np.array([0, -1.5, 1.5, -3, 3, -6], float)


def dosya_bul(ad):
    for klasor in (KOK, KOK.parent / "veri", KOK / "veri", KOK.parent):
        if (klasor / ad).exists():
            return klasor / ad
    raise FileNotFoundError(f"{ad} bulunamadı")


EKSEN = Eksen(dosya_bul("eksen.csv"))
HARITA = HaritaKontrol(dosya_bul("statik_harita.geojson").parent)
PKL = joblib.load(dosya_bul("bogaz_ai_captain.pkl"))
for _m in ("model_cog", "model_sog"):
    PKL[_m].set_params(n_jobs=1)          # tek satırlık tahminde iş parçacığı açmak yavaşlatır
PROFIL = ProfilModeli(joblib.load(dosya_bul("kaptan_profil.pkl")))
GEOD = Geod(ellps="WGS84")
_UTM_TERS = Transformer.from_crs("EPSG:32635", "EPSG:4326", always_xy=True)


def _kiyi_agaci():
    """Kara ve sığ su sınırının parçaları (metre, UTM): kıyı payını hızlı ölçmek için."""
    parcalar = []
    for g in (HARITA.kara, HARITA.sig_su):
        for halka in shapely.get_parts(shapely.get_rings(shapely.get_parts(g))):
            k = shapely.get_coordinates(halka)
            k = np.column_stack(xy(k[:, 1], k[:, 0]))
            parcalar.append(shapely.linestrings(np.stack([k[:-1], k[1:]], axis=1)))
    return shapely.STRtree(np.concatenate(parcalar))


KIYI = _kiyi_agaci()


# ------------------------------------------------------------------ trafik
def trafik_anlik(trafik, T, max_yas):
    """Bölüm 8.4, madde 1-4: her geminin son kaydı, T anına taşınmış konumuyla."""
    d = trafik[(trafik["ts"] >= T - max_yas) & (trafik["ts"] <= T)
               & (trafik["lat"].abs() <= 90) & (trafik["lon"].abs() <= 180)]
    # groupby().last() boş hızı eski kayıttan doldurur; kural son kaydın kendisini ister
    d = d.drop_duplicates("track_id", keep="last")
    d = d[d["sog"].notna() & d["cog"].notna() & (d["sog"] < GECERSIZ_SOG) & (d["cog"] < GECERSIZ_COG)].copy()
    if len(d):
        lat, lon = ilerlet(d["lat"].values, d["lon"].values, d["cog"].values, d["sog"].values,
                           (T - d["ts"]).values.astype(float))
        d["lat"], d["lon"] = np.asarray(lat), np.asarray(lon)
    return d.reset_index(drop=True)


def cpa_satirlari(durum, trafik, senaryo):
    """Bölüm 8.4: 2 nm içindeki gemiler için [(ts, track_id, cpa_nm, tcpa_sn), ...]."""
    k = senaryo["cpa_kontrol"]
    d = trafik_anlik(trafik, durum["ts"], k["kayit_yasi_max_sn"])
    if d.empty:
        return []
    rx = np.radians(d["lon"].values - durum["lon"]) * R_DUNYA * math.cos(math.radians(durum["lat"]))
    ry = np.radians(d["lat"].values - durum["lat"]) * R_DUNYA
    g, t = np.radians(d["cog"].values.astype(float)), math.radians(durum["cog"])
    vx = (d["sog"].values * np.sin(g) - durum["sog"] * math.sin(t)) * KNOT
    vy = (d["sog"].values * np.cos(g) - durum["sog"] * math.cos(t)) * KNOT
    v2 = vx ** 2 + vy ** 2
    tcpa = np.where(v2 > 0, -(rx * vx + ry * vy) / np.where(v2 > 0, v2, 1.0), 0.0)
    ileri = np.maximum(tcpa, 0.0)
    cpa = np.hypot(rx + vx * ileri, ry + vy * ileri) / NM
    icinde = np.hypot(rx, ry) <= k["yaricap_nm"] * NM
    return [(durum["ts"], int(i), round(float(c), 4), round(float(z), 2))
            for i, c, z in zip(d["track_id"].values[icinde], cpa[icinde], tcpa[icinde])]


# ------------------------------------------------------------------ modeller
def eksen_noktasi(s, e):
    """Eksen koordinatındaki (s, e) noktasının enlem ve boylamı."""
    s = np.clip(s, 0.0, EKSEN.uzunluk)
    i = np.clip(np.searchsorted(EKSEN.s0, s, side="right") - 1, 0, len(EKSEN.L) - 1)
    t = (s - EKSEN.s0[i]) / EKSEN.L[i]
    nx, ny = EKSEN.v0x[i] + t * EKSEN.wx[i], EKSEN.v0y[i] + t * EKSEN.wy[i]
    n = np.hypot(nx, ny)
    lon, lat = _UTM_TERS.transform(EKSEN.ax[i] + t * EKSEN.dx[i] + e * nx / n,
                                   EKSEN.ay[i] + t * EKSEN.dy[i] + e * ny / n)
    return lat, lon


def profil_karari(lat, lon, x, kayma=0.0):
    """Profil modelinin hedefine giden rota ve hedef hız. Diziyle çalışır."""
    lat, lon = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float))
    s, _, _ = EKSEN.s_e(lat, lon)
    e_hedef, _ = PROFIL.tahmin(x, s + ILERI_BAKIS_M)
    _, v_hedef = PROFIL.tahmin(x, s + 70.0)       # yaklaşık yarım adım ilerisi
    hlat, hlon = eksen_noktasi(s + ILERI_BAKIS_M, e_hedef + kayma)
    rota, _, _ = GEOD.inv(lon, lat, hlon, hlat)
    return np.atleast_1d(rota) % 360.0, v_hedef


def pkl_rotasi(durum, iz, komsu, gemi, dt):
    """bogaz_ai_captain.pkl'nin dt saniye sonrası için önerdiği rota (10 sn'lik alt adımlarla)."""
    lat, lon, cog, sog = (float(durum[k]) for k in ("lat", "lon", "cog", "sog"))
    rot = float(aci(cog, iz[-2]["cog"])) * 60.0 / dt if len(iz) > 1 else 0.0
    olcu = {k: float(gemi.get(k) or v) for k, v in (("length_m", 245.0), ("beam_m", 42.0), ("draft_m", 13.5))}
    k = komsu[["track_id", "lat", "lon", "sog", "cog"]].copy()
    n = max(1, int(round(dt / PKL_ADIM_SN)))
    h = dt / n
    for _ in range(n):
        s, e, yon = (float(a[0]) for a in EKSEN.s_e(lat, lon))
        satir = {"lat": lat, "lon": lon, "sog": sog, "heading": cog, "cog": cog, "rot_deg_min": rot, **olcu,
                 "s_km": s / 1000.0, "e_m": e, "channel_bearing": yon,
                 "heading_err_to_channel": float(aci(cog, yon)), "crab_angle_deg": 0.0,
                 **extract_traffic_features_at_step(lat, lon, sog, cog, s / 1000.0, e, k)}
        X = pd.DataFrame([satir])[PKL["feature_cols"]]
        fark = float(PKL["model_cog"].predict(X)[0])
        sog = float(PKL["model_sog"].predict(X)[0])
        cog, rot = (cog + fark) % 360.0, fark * 60.0 / h
        lat, lon = (float(a) for a in ilerlet(lat, lon, cog, sog, h))
        if len(k):
            k["lat"], k["lon"] = ilerlet(k["lat"].values, k["lon"].values, k["cog"].values, k["sog"].values,
                                         np.full(len(k), h))
    return cog


# ------------------------------------------------------------------ güvenlik kalkanı
def trafik_tahmini(trafik, komsu, T, sureler):
    """
    Komşuların T + sureler anlarındaki konumu (UTM, m; süre x gemi) ve tahmin hatasının ölçeği.
    Konum, kendi hız ve rotasıyla taşınır. Hata ölçeği paketteki AIS verisinden ölçüldü: düz giden
    geminin 60 sn sonraki konum hatası medyan 10 m, %95 64 m; dönen ya da yavaş gemide yaklaşık iki katı.
    """
    carpan = np.where(komsu["sog"].values < 5.0, 1.6, 1.0)
    # dönüş hızı: son kayıtla ondan önceki geçerli kayıt arasındaki rota farkı (derece/sn)
    g = trafik[trafik["track_id"].isin(komsu["track_id"]) & (trafik["cog"] < GECERSIZ_COG)]
    son = g["track_id"].map(komsu.set_index("track_id")["ts"])
    g = g[(g["ts"] < son) & (g["ts"] >= son - 60)].drop_duplicates("track_id", keep="last").set_index("track_id")
    onceki = g[["ts", "cog"]].reindex(komsu["track_id"])
    donus = np.abs(aci(komsu["cog"].values, onceki["cog"].values)) / (komsu["ts"].values - onceki["ts"].values)
    carpan = np.maximum(carpan, 1.0 + np.minimum(np.nan_to_num(donus) / 0.3, 1.0))
    carpan = np.where(komsu["sog"].values < 0.5, 0.5, carpan)                 # duran ya da demirli
    x, y = xy(komsu["lat"].values, komsu["lon"].values)
    v, c = komsu["sog"].values.astype(float) * KNOT, np.radians(komsu["cog"].values.astype(float))
    h = sureler[:, None]
    yas = T - komsu["ts"].values.astype(float)
    return x + v * np.sin(c) * h, y + v * np.cos(c) * h, carpan * ((h + yas) / 60.0) ** 1.6


def ileri_sar(durum, x, f, dt, kayma, hiz_farki, ilk=None):
    """Seçenekleri UFUK_ADIM adım ilerletir. Dönen: lat, lon (adım+1, seçenek) ve ilk adımın kararı."""
    n = len(kayma)
    lat, lon = np.full(n, durum["lat"]), np.full(n, durum["lon"])
    cog, sog = np.full(n, float(durum["cog"])), np.full(n, float(durum["sog"]))
    LAT, LON, karar1 = [lat], [lon], None
    for k in range(UFUK_ADIM):
        rota, hiz = ilk if (k == 0 and ilk is not None) else profil_karari(lat, lon, x, kayma)
        cog, sog = sinirla({"cog": cog, "sog": sog}, rota, hiz + (0.0 if k == 0 and ilk is not None else hiz_farki), f)
        karar1 = karar1 or (cog, sog)
        lat, lon = (np.asarray(a) for a in ilerlet(lat, lon, cog, sog, np.full(n, float(dt))))
        LAT.append(lat)
        LON.append(lon)
    return np.array(LAT), np.array(LON), karar1


def degerlendir(LAT, LON, TX, TY, olcek, sureler, dt, govde=None):
    """Her seçenek için: karaya oturur mu, kıyı payı eksik mi, ufuktaki toplam çarpışma olasılığı."""
    n = LAT.shape[1]
    derece = shapely.linestrings(np.stack([LON.T, LAT.T], axis=-1))
    oturma = shapely.intersects(HARITA.kara, derece) | shapely.intersects(HARITA.sig_su, derece)
    X, Y = xy(LAT, LON)
    kiyi = np.zeros(n, bool)
    kiyi[KIYI.query(shapely.linestrings(np.stack([X.T, Y.T], axis=-1)), "dwithin", distance=KIYI_PAYI_M)[0]] = True
    an = np.arange(len(LAT)) * dt
    px = np.array([np.interp(sureler, an, X[:, i]) for i in range(n)])     # (seçenek, süre)
    py = np.array([np.interp(sureler, an, Y[:, i]) for i in range(n)])
    gx, gy = TX[None] - px[:, :, None], TY[None] - py[:, :, None]

    def olasilik(d2):
        r = np.zeros_like(d2)
        for pay, sigma60 in ((0.65, 8.0), (0.35, 33.0)):      # olağan hata + manevra kuyruğu
            s2 = (sigma60 * olcek) ** 2 + YAKIN_M ** 2 / 2.0
            r += pay * YAKIN_M ** 2 / (2.0 * s2) * np.exp(-d2 / (2.0 * s2))
        return r

    risk = olasilik(gx ** 2 + gy ** 2)
    if govde is not None:
        L, B, boy, en, yon = govde
        k = np.minimum(np.ceil(sureler / dt).astype(int), len(LAT) - 1)
        tanker = np.arctan2(X[k] - X[k - 1], Y[k] - Y[k - 1]).T[:, :, None]
        a, c = np.abs(np.cos(yon - tanker)), np.abs(np.sin(yon - tanker))
        boyuna = (L + boy * a + en * c) / 2.0 + GOVDE_PAYI_M
        enine = (B + boy * c + en * a) / 2.0 + GOVDE_PAYI_M
        hx = (gx * np.sin(tanker) + gy * np.cos(tanker)) * YAKIN_M / np.maximum(boyuna, YAKIN_M)
        hy = (gx * np.cos(tanker) - gy * np.sin(tanker)) * YAKIN_M / np.maximum(enine, YAKIN_M)
        risk = np.maximum(risk, GOVDE_AGIRLIK * olasilik(hx ** 2 + hy ** 2))
    agirlik = np.exp(-np.maximum(sureler - 30.0, 0.0) / RISK_SONUM_SN)
    return oturma, kiyi, (risk.sum(axis=2) * agirlik).sum(axis=1)


def kalkan(durum, rota, hiz, x, trafik, komsu, f, dt, gemi):
    """Model kararı ufuk boyunca güvenliyse aynen, değilse risk + sapma maliyeti en düşük seçenek."""
    sureler = np.arange(ARA_SN, UFUK_ADIM * dt + 1e-6, ARA_SN)
    rx, ry = xy(komsu["lat"].values, komsu["lon"].values)
    ox, oy = xy(durum["lat"], durum["lon"])
    # ufukta ulaşılabilecek uzaklıktaki gemiler
    menzil = (komsu["sog"].values + f["sog_max_kn"]) * KNOT * UFUK_ADIM * dt + 500.0
    komsu = komsu[np.hypot(rx - ox, ry - oy) <= menzil]
    tahmin = trafik_tahmini(trafik, komsu, durum["ts"], sureler)
    govde = None
    if GOVDE_PAYI_M is not None and "length_m" in komsu:
        boy = pd.to_numeric(komsu["length_m"], errors="coerce").fillna(0.0).values
        boy = np.where(boy > 0, boy, 25.0)                                      # boyu bilinmeyen: küçük tekne
        en = pd.to_numeric(komsu["beam_m"], errors="coerce").fillna(0.0).values
        govde = (float(gemi.get("length_m") or 200.0), float(gemi.get("beam_m") or 32.0), boy,
                 np.where(en > 0, en, boy / 5.0), np.radians(komsu["cog"].values.astype(float)))

    LAT, LON, (c0, v0) = ileri_sar(durum, x, f, dt, np.zeros(1), np.zeros(1), ilk=(rota, hiz))
    oturma0, kiyi0, risk0 = degerlendir(LAT, LON, *tahmin, sureler, dt, govde)
    if not oturma0[0] and not kiyi0[0] and risk0[0] < RISK_ESIK:
        return rota, hiz

    kayma, fark = (a.ravel() for a in np.meshgrid(KAYMALAR, HIZ_FARKLARI, indexing="ij"))
    LAT, LON, (c1, v1) = ileri_sar(durum, x, f, dt, kayma, fark)
    oturma, kiyi, risk = degerlendir(LAT, LON, *tahmin, sureler, dt, govde)
    sapma = np.abs(kayma) / 100.0 + np.abs(fark) + 0.1 * (kayma < 0)          # eşitlikte sancak
    # model kararı da aday; karaya oturan seçenek ancak başka seçenek yoksa kalır
    c1, v1 = np.append(c0, c1), np.append(v0, v1)
    maliyet = (np.append(0.0, sapma) + RISK_AGIRLIK * np.append(risk0, risk)
               + 3.0 * np.append(kiyi0, kiyi) + 1e6 * np.append(oturma0, oturma))
    i = int(np.argmin(maliyet))
    return float(c1[i]), float(v1[i])


# ------------------------------------------------------------------ karar
def karar(durum, iz, trafik, senaryo):
    """Bir sonraki adımın rotası (derece) ve hızı (kn). trafik: yalnızca ts <= durum["ts"] kayıtları."""
    f, dt = senaryo["fizik"], float(senaryo["adim_sn"])
    trafik = trafik[trafik["ts"] >= durum["ts"] - 300]
    komsu = trafik_anlik(trafik, durum["ts"], senaryo["cpa_kontrol"]["kayit_yasi_max_sn"])
    x = ozellik(EKSEN, senaryo["gemi"], senaryo["baslangic"], senaryo.get("gecmis", []))

    rota, hiz = profil_karari(durum["lat"], durum["lon"], x)
    rota, hiz = float(rota[0]), float(hiz[0])
    rota = (rota + PKL_AGIRLIK * float(aci(pkl_rotasi(durum, iz, komsu, senaryo["gemi"], dt), rota))) % 360.0
    return kalkan(durum, rota, hiz, x, trafik, komsu, f, dt, senaryo["gemi"])


# ------------------------------------------------------------------ iskelet
def sinirla(durum, rota, hiz, f):
    fark = np.clip((rota - durum["cog"] + 180) % 360 - 180, -f["rota_degisim_max_derece"], f["rota_degisim_max_derece"])
    alt = np.maximum(f["sog_min_kn"], durum["sog"] - f["hiz_degisim_max_kn"])
    ust = np.minimum(f["sog_max_kn"], durum["sog"] + f["hiz_degisim_max_kn"])
    return (durum["cog"] + fark) % 360, np.clip(hiz, alt, ust)


def simule_et(s):
    """Senaryoyu baştan sona yürütür. (iz, cpa) listelerini döner."""
    dt, f, b = s["adim_sn"], s["fizik"], s["baslangic"]
    son_ts = s["t0_ts"] + s["bitis"]["max_sure_sn"]
    tum_trafik = pd.DataFrame(s["trafik"]).sort_values("ts", kind="mergesort").reset_index(drop=True)
    for k in ("lat", "lon", "sog", "cog"):
        tum_trafik[k] = pd.to_numeric(tum_trafik[k], errors="coerce")

    durum = {"t": 0, "ts": b["ts"], "lat": b["lat"], "lon": b["lon"], "cog": b["cog"], "sog": b["sog"]}
    iz, cpa = [durum], []
    while True:
        trafik = tum_trafik[tum_trafik["ts"] <= durum["ts"]]  # ileriye bakmak yasak
        cpa += cpa_satirlari(durum, trafik, s)
        if durum["lat"] >= s["bitis"]["cikis_enlemi"] or durum["ts"] + dt > son_ts:
            break
        rota, hiz = sinirla(durum, *karar(durum, iz, trafik, s), f)
        rota, hiz = round(float(rota), 6), round(float(hiz), 6)
        lat, lon = ilerlet(durum["lat"], durum["lon"], rota, hiz, dt)
        durum = {"t": durum["t"] + 1, "ts": durum["ts"] + dt, "lat": float(lat), "lon": float(lon),
                 "cog": rota, "sog": hiz}
        iz.append(durum)
    return iz, cpa


def calistir(senaryo_yolu, cikti):
    s = json.loads(Path(senaryo_yolu).read_text(encoding="utf-8"))
    sid = s["senaryo_id"]
    iz, cpa = simule_et(s)
    cikti = Path(cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(iz)[["t", "ts", "lat", "lon", "cog", "sog"]].to_csv(
        cikti / f"iz_{sid}.csv", index=False, float_format="%.8f")
    pd.DataFrame(cpa, columns=["ts", "track_id", "cpa_nm", "tcpa_sn"]).to_csv(cikti / f"cpa_{sid}.csv", index=False)
    print(f"{sid}: {len(iz)} adım, çıkış {'var' if iz[-1]['lat'] >= s['bitis']['cikis_enlemi'] else 'yok'}")


if __name__ == "__main__":
    for akim in (sys.stdout, sys.stderr):
        try:
            akim.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if len(sys.argv) != 3:
        sys.exit("kullanım: python calistir.py <senaryo.json> <cikti_klasoru>")
    calistir(sys.argv[1], sys.argv[2])
