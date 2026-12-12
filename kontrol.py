"""
Boğaz Tanker Hackathonu - teslim öncesi çıktı kontrolü.

Paketin kök klasöründe (kod/ ve veri/ ile aynı yerde) çalıştırın:

    python kontrol.py <senaryo.json> <cikti_klasoru>
    python kontrol.py <senaryo_klasoru> <cikti_klasoru>      # klasördeki bütün senaryolar

Raporu ekrana ve <cikti_klasoru>/kontrol_raporu.txt dosyasına yazar; bu dosya teslime dahildir.

Puanlayıcı biçim kontrolünü, fizik kontrolünü ve benzerlik ölçümünü bu dosyadan alır.
Burada "HATA" veren dosya puanlanmaz. CPA değerlerinin doğruluğu burada kontrol edilmez.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Geod

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK / "kod"))
from bogaz import Eksen, ilerlet           # noqa: E402
from harita_kontrol import HaritaKontrol   # noqa: E402

IZ_KOLON = ["t", "ts", "lat", "lon", "cog", "sog"]
CPA_KOLON = ["ts", "track_id", "cpa_nm", "tcpa_sn"]
FIZIK_TOL = 0.001
YON_TOL_DERECE = 3.0
IZGARA_M = 100.0
GECERSIZ_SOG, GECERSIZ_COG = 102.2, 360.0
KNOT, NM, R_DUNYA = 1852.0 / 3600.0, 1852.0, 6371008.8
CARPISMA_M = 50.0

EKSEN = Eksen(KOK / "veri" / "eksen.csv")
HARITA = HaritaKontrol(KOK / "veri")
GEOD = Geod(ellps="WGS84")


def aci_farki(a, b):
    return np.abs((np.asarray(a, float) - np.asarray(b, float) + 180) % 360 - 180)


def fizik_degeri(f, *adlar):
    for ad in adlar:
        if ad in f:
            return float(f[ad])
    raise KeyError(f"fizik alanında {adlar} yok")


def csv_oku(yol):
    """CSV okur. Türkçe Excel'in noktalı virgüllü, virgül ondalıklı biçimini de kabul eder. (df, uyari)"""
    df = pd.read_csv(yol, encoding="utf-8-sig")
    if len(df.columns) == 1 and ";" in str(df.columns[0]):
        return pd.read_csv(yol, sep=";", decimal=",", encoding="utf-8-sig"), "noktalı virgüllü CSV; kabul edildi ama virgülle ayırın"
    return df, ""


# ------------------------------------------------------------------ iz
def iz_oku(yol, s):
    """Biçim kontrolü. (iz, "") ya da (None, gerekçe) döner."""
    yol = Path(yol)
    if not yol.exists():
        return None, "iz dosyası yok"
    try:
        iz, _ = csv_oku(yol)
    except Exception as ex:
        return None, f"iz okunamadı ({ex})"
    iz.columns = [str(k).strip() for k in iz.columns]
    eksik = [k for k in IZ_KOLON if k not in iz.columns]
    if eksik:
        return None, f"eksik kolon {eksik}"
    iz = iz[IZ_KOLON].apply(pd.to_numeric, errors="coerce")
    if len(iz) < 2 or iz.isna().any().any():
        return None, "iz boş, tek satır ya da sayısal olmayan değer var"
    adim = np.arange(len(iz))
    if not ((iz["t"].values == adim).all() or np.allclose(iz["t"].values, adim * s["adim_sn"])):
        return None, "t, 0'dan başlayıp birer artan adım numarası değil"
    if not np.allclose(iz["ts"].values, s["t0_ts"] + s["adim_sn"] * adim, atol=1e-6):
        return None, "ts, t0_ts'den başlayıp 30 sn artmıyor"
    b = s["baslangic"]
    if abs(iz["lat"].iloc[0] - b["lat"]) > 1e-6 or abs(iz["lon"].iloc[0] - b["lon"]) > 1e-6:
        return None, "ilk satır başlangıç konumu değil"
    if abs(iz["sog"].iloc[0] - b["sog"]) > 1e-3 or aci_farki(iz["cog"].iloc[0], b["cog"]) > 1e-3:
        return None, "ilk satır başlangıç hızı ya da rotası değil"
    if iz["ts"].iloc[-1] - s["t0_ts"] > s["bitis"]["max_sure_sn"]:
        return None, "süre sınırı (max_sure_sn) aşılmış"
    if (iz["lat"].abs() > 90).any() or (iz["lon"].abs() > 180).any():
        return None, "geçersiz koordinat var"
    return iz, ""


def cikisa_kes(iz, s):
    """İzi çıkış enlemini geçtiği ilk adımda keser. (iz, cikti_mi)"""
    gecti = np.flatnonzero(iz["lat"].values >= s["bitis"]["cikis_enlemi"])
    if len(gecti) == 0:
        return iz.reset_index(drop=True), False
    return iz.iloc[: gecti[0] + 1].reset_index(drop=True), True


def fizik_ihlalleri(iz, s):
    """Her adım (satır 1, 2, ...) için ihlal nedenleri. Boş tablo = ihlal yok."""
    f = s["fizik"]
    rota_max = fizik_degeri(f, "rota_degisim_max_derece", "rota_degisim_max")
    hiz_max = fizik_degeri(f, "hiz_degisim_max_kn", "hiz_degisim_max")
    sog_min = fizik_degeri(f, "sog_min_kn", "sog_min")
    sog_max = fizik_degeri(f, "sog_max_kn", "sog_max")
    lat, lon = iz["lat"].values, iz["lon"].values
    cog, sog = iz["cog"].values % 360, iz["sog"].values
    c0, c1, v0, v1 = cog[:-1], cog[1:], sog[:-1], sog[1:]
    yon, _, d = GEOD.inv(lon[:-1], lat[:-1], lon[1:], lat[1:])
    yon, d = np.asarray(yon) % 360, np.asarray(d)
    dt = s["adim_sn"]
    dmax = np.maximum(v0, v1) * KNOT * dt * 1.02 + 1.0
    dmin = np.minimum(v0, v1) * KNOT * dt * 0.98 - 1.0
    orta = (c0 + ((c1 - c0 + 180) % 360 - 180) / 2) % 360
    kontroller = {
        "rota değişimi": aci_farki(c0, c1) > rota_max + FIZIK_TOL,
        "hız değişimi": np.abs(v1 - v0) > hiz_max + FIZIK_TOL,
        "hız alt sınırı": v1 < sog_min - FIZIK_TOL,
        "hız üst sınırı": v1 > sog_max + FIZIK_TOL,
        "gidilen mesafe hızlarla uyuşmuyor": (d > dmax) | (d < dmin),
        "hareket yönü rotalarla uyuşmuyor": (d >= 5.0) & (aci_farki(yon, orta) > aci_farki(c0, c1) / 2 + YON_TOL_DERECE),
    }
    satir = [(i + 1, ad) for ad, m in kontroller.items() for i in np.flatnonzero(m)]
    return pd.DataFrame(satir, columns=["adim", "neden"]).sort_values("adim", kind="mergesort")


def fizik_ihlal_adimi(iz, s):
    return int(fizik_ihlalleri(iz, s)["adim"].nunique())


# ------------------------------------------------------------------ benzerlik (puanlamadaki ölçüm)
def _profil(df):
    df = df.sort_values("ts")
    s, e, _ = EKSEN.s_e(df["lat"].values, df["lon"].values)
    s = np.maximum.accumulate(s)
    ilk = np.r_[True, np.diff(s) > 0]
    return (s[ilk], e[ilk], df["ts"].values[ilk].astype(float),
            pd.to_numeric(df["sog"], errors="coerce").values[ilk].astype(float))


def iz_metrikleri(iz, gercek):
    """Eksen boyunca 100 m aralıklarla yol (m), zaman (sn) ve hız (kn) hatası."""
    gercek = gercek[(gercek["lat"].abs() <= 90) & (gercek["lon"].abs() <= 180)]
    s1, e1, t1, v1 = _profil(iz)
    s2, e2, t2, v2 = _profil(gercek)
    lo = np.ceil(max(s1[0], s2[0]) / IZGARA_M) * IZGARA_M
    hi = min(s1[-1], s2[-1])
    izgara = np.arange(lo, hi + 1e-9, IZGARA_M)
    if len(izgara) < 2:
        raise ValueError("karşılaştırılacak ortak yol yok")

    def hiz(s, v):
        ok = np.isfinite(v) & (v >= 0) & (v < GECERSIZ_SOG)
        return np.interp(izgara, s[ok], v[ok])

    return {
        "yol_hatasi_m": float(np.mean(np.abs(np.interp(izgara, s1, e1) - np.interp(izgara, s2, e2)))),
        "zaman_hatasi_sn": float(np.mean(np.abs(np.interp(izgara, s1, t1) - np.interp(izgara, s2, t2)))),
        "hiz_hatasi_kn": float(np.mean(np.abs(hiz(s1, v1) - hiz(s2, v2)))),
        "karsilastirilan_km": float((izgara[-1] - izgara[0]) / 1000),
    }


# ------------------------------------------------------------------ CPA dosyası (yalnızca biçim)
def cpa_oku(yol):
    """(df, hata, uyari). df yalnızca biçimi doğru satırları içerir."""
    yol = Path(yol)
    if not yol.exists():
        return None, "CPA dosyası yok", ""
    try:
        c, uyari = csv_oku(yol)
    except Exception as ex:
        return None, f"CPA dosyası okunamadı ({ex})", ""
    c.columns = [str(k).strip() for k in c.columns]
    eksik = [k for k in CPA_KOLON if k not in c.columns]
    if eksik:
        return None, f"CPA dosyasında eksik kolon {eksik}", uyari
    c = c[CPA_KOLON].apply(pd.to_numeric, errors="coerce")
    bos = int(c.isna().any(axis=1).sum())
    if bos:
        uyari += f"; sayısal olmayan ya da boş {bos} satır yok sayılır"
    c = c.dropna()
    c["ts"] = c["ts"].round().astype("int64")
    c["track_id"] = c["track_id"].round().astype("int64")
    return c, "", uyari.strip("; ")


# ------------------------------------------------------------------ rapor
def trafik_hazirla(s):
    tr = pd.DataFrame(s["trafik"])[["ts", "track_id", "lat", "lon", "sog", "cog"]]
    tr = tr.apply(pd.to_numeric, errors="coerce").dropna(subset=["ts", "track_id", "lat", "lon"])
    tr = tr[(tr["lat"].abs() <= 90) & (tr["lon"].abs() <= 180)]
    return tr.sort_values("ts", kind="mergesort").reset_index(drop=True)


def en_yakin_gemi(s, iz, tr=None):
    """
    Her adımda en yakın trafik gemisine mesafe (m). Puanlamadaki çarpışma kontrolüyle aynıdır:
    son 180 sn'deki son kayıt (aynı ts'de dosyada sonraki), geçerli hız/rota, kendi hız ve rotasıyla
    adım zamanına taşınmış konum. Sütunlar: ts, track_id, mesafe_m.
    """
    if tr is None:
        tr = trafik_hazirla(s)
    yas_max = s["cpa_kontrol"]["kayit_yasi_max_sn"]
    t = tr["ts"].values
    satir = []
    for lat0, lon0, T in iz[["lat", "lon", "ts"]].itertuples(index=False):
        w = tr.iloc[np.searchsorted(t, T - yas_max, side="left"): np.searchsorted(t, T, side="right")]
        w = w.drop_duplicates("track_id", keep="last")
        w = w[w["sog"].notna() & w["cog"].notna() & (w["sog"] < GECERSIZ_SOG) & (w["cog"] < GECERSIZ_COG)]
        if w.empty:
            continue
        hlat, hlon = ilerlet(w["lat"].values, w["lon"].values, w["cog"].values, w["sog"].values, T - w["ts"].values)
        dx = np.radians(np.asarray(hlon, float) - lon0) * R_DUNYA * np.cos(np.radians(lat0))
        dy = np.radians(np.asarray(hlat, float) - lat0) * R_DUNYA
        d = np.hypot(dx, dy)
        i = int(np.argmin(d))
        satir.append((int(round(T)), int(w["track_id"].values[i]), float(d[i])))
    return pd.DataFrame(satir, columns=["ts", "track_id", "mesafe_m"])


RAPOR = []


def yaz(*parca):
    satir = " ".join(str(p) for p in parca)
    print(satir)
    RAPOR.append(satir)


def kontrol_et(senaryo_yolu, cikti):
    s = json.loads(Path(senaryo_yolu).read_text(encoding="utf-8"))
    sid, cikti = s["senaryo_id"], Path(cikti)
    yaz(f"\n=== {sid} ===")
    hata_var = False

    iz, hata = iz_oku(cikti / f"iz_{sid}.csv", s)
    if iz is None:
        yaz(f"  HATA  iz_{sid}.csv: {hata} -> bu final puanlanmaz")
        hata_var = True
    else:
        iz, cikti_var = cikisa_kes(iz, s)
        fz = fizik_ihlalleri(iz, s)
        kontrol = HARITA.adim_kontrol(iz["lat"].values, iz["lon"].values)
        karaya = np.flatnonzero(kontrol["karaya_oturma"]) + 1
        kapsam_disi = int(kontrol["kapsam_disi"].sum())
        yakin = en_yakin_gemi(s, iz)
        carpisma = yakin[yakin["mesafe_m"] < CARPISMA_M]
        yaz(f"  iz: {len(iz)} adım, çıkış {'var' if cikti_var else 'YOK'}")
        if fz.empty:
            yaz("  fizik: ihlal yok")
        else:
            yaz(f"  UYARI fizik ihlali {fz['adim'].nunique()} adımda, ilkleri:")
            for a, n in fz.head(5).itertuples(index=False):
                yaz(f"        adım {a}: {n}")
        yaz(f"  karaya oturma: {len(karaya)} adım" + (f" (ilkleri {karaya[:5].tolist()})" if len(karaya) else ""))
        if kapsam_disi:
            yaz(f"  bilgi: {kapsam_disi} adım harita kapsamı dışında (puanı etkilemez)")
        if len(yakin):
            r = yakin.loc[yakin["mesafe_m"].idxmin()]
            yaz(f"  en yakın geçiş: {r['mesafe_m']:.0f} m (adım {int((r['ts'] - s['t0_ts']) // s['adim_sn'])}, track_id {int(r['track_id'])})")
        if len(carpisma):
            adimlar = ((carpisma["ts"] - s["t0_ts"]) // s["adim_sn"]).astype(int).tolist()
            yaz(f"  UYARI çarpışma (50 m altı) {len(carpisma)} adımda: {adimlar[:5]}")
        kapi = [n for n, k in [("çıkış yok", not cikti_var), ("fizik ihlali", not fz.empty),
                               ("karaya oturma", len(karaya) > 0), ("çarpışma", len(carpisma) > 0)] if k]
        yaz("  1-3. maddeler: " + ("puanlanır" if not kapi else "bu finalde 0 (" + ", ".join(kapi) + ")"))
        if "gercek_iz" in s:
            m = iz_metrikleri(iz, pd.DataFrame(s["gercek_iz"]))
            yaz(f"  açık senaryo, gerçek ize göre: yol {m['yol_hatasi_m']:.1f} m, zaman {m['zaman_hatasi_sn']:.1f} sn, "
                  f"hız {m['hiz_hatasi_kn']:.2f} kn ({m['karsilastirilan_km']:.1f} km karşılaştırıldı)")

    c, hata, uyari = cpa_oku(cikti / f"cpa_{sid}.csv")
    if c is None:
        yaz(f"  HATA  cpa_{sid}.csv: {hata} -> 5. madde bu finalde 0")
        hata_var = True
    else:
        if uyari:
            yaz(f"  UYARI cpa: {uyari}")
        if iz is not None:
            disarida = int((~c["ts"].isin(iz["ts"].astype("int64"))).sum())
            if disarida:
                yaz(f"  UYARI cpa: {disarida} satırın ts'si izdeki adımlarla eşleşmiyor")
        bilinmeyen = int((~c["track_id"].isin(pd.DataFrame(s["trafik"])["track_id"])).sum())
        if bilinmeyen:
            yaz(f"  UYARI cpa: {bilinmeyen} satırın track_id'si trafikte yok")
        cift = int(c.duplicated(["ts", "track_id"]).sum())
        if cift:
            yaz(f"  UYARI cpa: {cift} tekrarlı (ts, track_id) satırı; ilki kullanılır")
        if (c["cpa_nm"] < 0).any():
            yaz("  UYARI cpa: negatif cpa_nm var")
        yaz(f"  cpa: {len(c)} satır, {c['ts'].nunique()} adımda (değerlerin doğruluğu burada kontrol edilmez)")
    return not hata_var


def utf8_cikti():
    for akim in (sys.stdout, sys.stderr):
        try:
            akim.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def main():
    utf8_cikti()
    if len(sys.argv) != 3:
        sys.exit("kullanım: python kontrol.py <senaryo.json | senaryo_klasoru> <cikti_klasoru>")
    hedef = Path(sys.argv[1])
    senaryolar = sorted(hedef.glob("*.json")) if hedef.is_dir() else [hedef]
    cikti = Path(sys.argv[2])
    yaz(f"kontrol.py raporu - {datetime.now():%Y-%m-%d %H:%M} - {len(senaryolar)} senaryo - {cikti.resolve()}")
    sonuc = [kontrol_et(p, cikti) for p in senaryolar]
    yaz(f"\n{sum(sonuc)}/{len(sonuc)} senaryoda biçim hatası yok.")
    if cikti.is_dir():
        (cikti / "kontrol_raporu.txt").write_text("\n".join(RAPOR) + "\n", encoding="utf-8")
        print(f"Rapor yazıldı: {cikti / 'kontrol_raporu.txt'}")
    sys.exit(0 if all(sonuc) else 1)


if __name__ == "__main__":
    main()
