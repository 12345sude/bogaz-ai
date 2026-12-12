"""
Veri analizi, anomali tespiti ve sonuç grafikleri.

    python kod/veri_analizi.py [veri] [anomali] [sonuc]      (paketin kök klasöründe; argümansız hepsi)

veri    : veri setinin özeti, dağılımlar, korelasyon, Boğaz boyunca hız ve yanal konum
anomali : 53 günlük ham AIS'te kural tabanlı tarama + 461 geçişte Isolation Forest
sonuc   : yapay kaptanın izleri (harita ve s-e), doğal hareket karşılaştırması, CPA/TCPA'nın zamanla değişimi
Sonuç: sunum/tablolar/ ve sunum/grafikler/. Kaptan bu dosyayı kullanmaz.
"""
import gc
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bogaz import Eksen, ilerlet
from grafik_stili import GRI, KIRMIZI, KOK, MAVI, MOR, MUREKKEP, SARI, SOLUK, TURKUAZ, TURUNCU, kaydet, plt, tablo_yaz
from profil_model import IZGARA, aci, veri_hazirla

VERI = KOK / "veri"
EKSEN = Eksen(VERI / "eksen.csv")
YERLER = [(41.0456, "15 Temmuz"), (41.0913, "FSM"), (41.2031, "YSS")]


def katalog():
    return pd.read_csv(VERI / "gecis_katalogu.csv", dtype={"passage_id": str})


def yer_cizgileri(ax):
    for enlem, ad in YERLER:
        i = int(np.argmin(np.abs(EKSEN.lat - enlem)))
        s = EKSEN.s_e(EKSEN.lat[i], EKSEN.lon[i])[0][0] / 1000
        ax.axvline(s, color="#c2c2c2", lw=1, ls=":")
        ax.text(s, 1.0, f" {ad}", transform=ax.get_xaxis_transform(), color=SOLUK, fontsize=8.5, va="top")


# ------------------------------------------------------------------ 1. veri
def veri():
    from scipy import stats
    kat = katalog()
    X, E, V, gemi = veri_hazirla(VERI, KOK / "senaryolar")
    gunler = list((KOK / "ais_data").glob("**/ais_*.json")) + list(VERI.glob("ais/ais_*.json"))
    tablo_yaz(pd.DataFrame([
        ("Ham AIS dosyası (gün)", len(gunler), "53 günlük JSON"),
        ("Tanker geçişi", len(kat), "gecis_katalogu.csv"),
        ("Kalite filtresinden geçen", int(kat["egitime_uygun"].sum()), "egitime_uygun"),
        ("Veri hatası taşıyan (çıkarıldı)", int((kat["egitime_uygun"] & kat["veri_hatasi"]).sum()), "veri_hatasi"),
        ("Açık senaryo (eğitimden çıkarıldı)", 3, "acik_01-03"),
        ("Eğitim + doğrulama", len(X), f"{len(set(gemi))} farklı gemi"),
        ("Her katta test", f"~{len(X) // 8}", "8 kat, aynı gemi iki tarafta bulunmaz"),
    ], columns=["Aşama", "Sayı", "Açıklama"]), "veri_seti")

    temiz = kat[kat["egitime_uygun"] & ~kat["veri_hatasi"]]
    adlar = {"length_m": "Boy (m)", "draft_m": "Su çekimi (m)", "ort_hiz_kn": "Ortalama hız (kn)", "sure_dk": "Geçiş süresi (dk)"}
    d = temiz[list(adlar)].rename(columns=adlar)
    oz = d.describe(percentiles=[0.05, 0.5, 0.95]).T[["count", "mean", "std", "min", "5%", "50%", "95%", "max"]].round(2)
    oz["çarpıklık"] = d.skew().round(2)
    tablo_yaz(oz.reset_index().rename(columns={"index": "Büyüklük"}), "istatistik_ozeti")

    sinif = pd.cut(temiz["length_m"], [0, 120, 160, 200, 400], labels=["<120 m", "120-160 m", "160-200 m", ">200 m"], right=False)
    g = temiz.groupby(sinif, observed=True)["ort_hiz_kn"]
    H, p = stats.kruskal(*[v.values for _, v in g])
    sure = temiz.groupby(sinif, observed=True)["sure_dk"]
    tablo_yaz(pd.DataFrame({"Boy sınıfı": list(g.groups), "Geçiş": g.size().values, "Medyan hız (kn)": g.median().round(2).values,
                            "Hız std (kn)": g.std().round(2).values, "Medyan süre (dk)": sure.median().round(1).values}), "boy_sinifi")
    print(f"Kruskal-Wallis (boy sınıfına göre hız): H={H:.1f}, p={p:.2g}")

    fig, eks = plt.subplots(1, 3, figsize=(13, 3.9))
    for ax, (k, b) in zip(eks, (("length_m", "Tanker boyu (m)"), ("ort_hiz_kn", "Ortalama hız (kn)"), ("sure_dk", "Geçiş süresi (dk)"))):
        ax.hist(temiz[k].dropna(), bins=24, color=MAVI, edgecolor="white", linewidth=1.5)
        m = temiz[k].median()
        ax.axvline(m, color=TURUNCU)
        ax.text(m, ax.get_ylim()[1] * 1.0, f" medyan {m:.1f}", color=MUREKKEP, fontsize=10, va="top")
        ax.set_title(b)
        ax.grid(axis="x", visible=False)
    eks[0].set_ylabel("Geçiş sayısı")
    kaydet(fig, "veri_dagilimlari")

    s = IZGARA / 1000
    fig, eks = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True)
    for ax, D, b, birim in ((eks[0], V, "Boğaz boyunca hız", "Hız (kn)"), (eks[1], E, "Boğaz boyunca yanal konum (sağ +)", "Eksenden sapma e (m)")):
        q = np.percentile(D, [5, 25, 50, 75, 95], axis=0)
        ax.fill_between(s, q[0], q[4], color="#cce3fd", lw=0, label="%5-95")
        ax.fill_between(s, q[1], q[3], color="#84b9f3", lw=0, label="%25-75")
        ax.plot(s, q[2], color="#0f4a96", label="medyan")
        ax.set_title(f"{b} ({len(D)} geçiş)", pad=14)
        ax.set_ylabel(birim)
        yer_cizgileri(ax)
    eks[0].legend(ncol=3, loc="lower right")
    eks[1].set_xlabel("Eksen boyunca gidilen mesafe s (km)")
    kaydet(fig, "bogaz_boyunca_profil")

    cols = {"length_m": "Boy", "beam_m": "En", "draft_m": "Su çekimi", "ort_hiz_kn": "Ort. hız", "sure_dk": "Süre"}
    k = temiz[list(cols)].rename(columns=cols).copy()
    k["Giriş saati"] = pd.to_datetime(temiz["giris_ts"], unit="s").dt.hour
    R = k.corr(method="spearman")
    from matplotlib.colors import LinearSegmentedColormap
    renk = LinearSegmentedColormap.from_list("rb", ["#dc3c3d", "#efefef", "#257de0"])
    fig, ax = plt.subplots(figsize=(6.4, 5.3))
    im = ax.imshow(R, cmap=renk, vmin=-1, vmax=1)
    ax.set_xticks(range(len(R)), R.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(R)), R.columns)
    for i in range(len(R)):
        for j in range(len(R)):
            ax.text(j, i, f"{R.iloc[i, j]:.2f}", ha="center", va="center", fontsize=10, color="white" if abs(R.iloc[i, j]) > 0.75 else MUREKKEP)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    fig.colorbar(im, shrink=0.8).outline.set_visible(False)
    ax.set_title("Sıra korelasyonu (Spearman)")
    kaydet(fig, "korelasyon")


# ------------------------------------------------------------------ 2. anomali
def metre(lat, lon):
    return np.hypot(np.diff(lat) * 111050.0, np.diff(lon) * 111320.0 * math.cos(math.radians(41.1)))


def gun_tara(dosya):
    """Bir günün bütün gemilerinde fizik ve süreklilik kurallarını çiğneyen olaylar."""
    d = json.loads(dosya.read_text(encoding="utf-8"))
    olay, kayit, bozuk = [], 0, 0
    for v in d["vessels"]:
        k = np.array([[p["ts"], p["lat"] if p["lat"] is not None else 91, p["lon"] if p["lon"] is not None else 181,
                       p["sog"] if p["sog"] is not None else 102.3, p["cog"] if p["cog"] is not None else 360] for p in v["positions"]], float)
        if not len(k):
            continue
        kayit += len(k)
        gecersiz = (np.abs(k[:, 1]) > 90) | (np.abs(k[:, 2]) > 180)
        bozuk += int((gecersiz | (k[:, 3] >= 102.2) | (k[:, 4] >= 360)).sum())
        k = k[~gecersiz]
        k = k[np.unique(k[:, 0], return_index=True)[1]]
        if len(k) < 12:
            continue
        dt, m = np.diff(k[:, 0]), metre(k[:, 1], k[:, 2])
        kn = m / dt / 0.514444
        sog = np.where(k[:, 3] < 102.2, k[:, 3], np.nan)
        icte = (k[1:, 1] > 41.02) & (k[1:, 1] < 41.22)

        def ekle(tur, i, deger):
            olay.append((d["date"], tur, v["track_id"], v["ship_type"], int(k[i + 1, 0]), round(k[i + 1, 1], 5), round(k[i + 1, 2], 5), round(float(deger), 1)))

        for i in np.flatnonzero((kn > 38) & (m > 200) & icte):
            ekle("Konum sıçraması (kn)", i, kn[i])
        for i in np.flatnonzero((dt > 600) & (dt < 7200) & (sog[:-1] > 4) & (sog[1:] > 4) & icte):
            ekle("AIS boşluğu (sn)", i, dt[i])
        # beyan edilen hız, kat edilen yolla 10 kn'den fazla çelişiyor (iki ardışık aralıkta)
        ters = np.abs(kn - (sog[:-1] + sog[1:]) / 2) > 10
        for i in np.flatnonzero(ters[:-1] & ters[1:] & (kn[:-1] < 38) & icte[:-1])[:1]:
            ekle("Hız tutarsızlığı (kn)", i, abs(kn[i] - sog[i]))
    return olay, kayit, bozuk, len(d["vessels"])


def anomali():
    from sklearn.ensemble import IsolationForest
    dosyalar = sorted((KOK / "ais_data").glob("**/ais_*.json")) or sorted(VERI.glob("ais/ais_*.json"))
    olay, sayim = [], []
    for i, f in enumerate(dosyalar):
        o, n, b, g = gun_tara(f)
        olay += o
        sayim.append((f.stem[4:], n, b, g))
        gc.collect()
        if i % 10 == 9:
            print(f"  {i + 1}/{len(dosyalar)} gün", flush=True)
    D = pd.DataFrame(olay, columns=["gun", "tur", "track_id", "gemi_tipi", "ts", "lat", "lon", "deger"])
    S = pd.DataFrame(sayim, columns=["gun", "kayit", "gecersiz", "gemi"])
    D.to_csv(KOK / "sunum" / "tablolar" / "anomali_olaylari.csv", index=False, encoding="utf-8-sig")
    oz = D.groupby("tur").agg(Olay=("ts", "size"), Gemi=("track_id", "nunique"), Gün=("gun", "nunique"), Medyan=("deger", "median"), Enbüyük=("deger", "max"))
    oz = oz.reset_index().rename(columns={"tur": "Anomali türü"})
    tablo_yaz(oz, "anomali_ozeti")
    print(f"taranan: {len(S)} gün, {S.kayit.sum():,} kayıt; geçersiz alanlı kayıt {S.gecersiz.sum():,} (%{100 * S.gecersiz.sum() / S.kayit.sum():.2f})")

    turler = list(oz["Anomali türü"])
    renkler = [MAVI, TURUNCU, TURKUAZ]
    P = D.pivot_table(index="gun", columns="tur", values="ts", aggfunc="size").reindex(S["gun"]).fillna(0)
    fig, eks = plt.subplots(len(turler), 1, figsize=(12, 6), sharex=True)
    for ax, t, r in zip(eks, turler, renkler):
        y = P[t].values
        ax.bar(range(len(y)), y, color=r, width=0.8)
        for i in np.flatnonzero(S["kayit"].values < S["kayit"].median() / 2):
            ax.text(i, y.max() * 0.08, "veri eksik", rotation=90, ha="center", va="bottom", color=SOLUK, fontsize=8.5)
        ax.set_title(f"{t.split(' (')[0]}: {int(y.sum())} olay", fontsize=11)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.2)
    eks[-1].set_xticks(range(0, len(P), 7), [g[5:] for g in P.index[::7]])
    eks[1].set_ylabel("Günlük olay sayısı")
    kaydet(fig, "anomali_gunluk")

    kat = katalog()
    oz_k = ["sure_dk", "kayit", "medyan_sn", "en_buyuk_sn", "bosluk_orani", "ort_hiz_kn", "durma_dk", "length_m"]
    Z = kat[oz_k].fillna(kat[oz_k].median()).copy()
    for c in ("kayit", "medyan_sn", "en_buyuk_sn"):
        Z[c] = np.log1p(Z[c])
    Z = (Z - Z.median()) / (Z.std() + 1e-9)
    orman = IsolationForest(n_estimators=400, contamination=0.05, random_state=42).fit(Z)
    kat["puan"], aykiri = -orman.score_samples(Z), orman.predict(Z) == -1
    neden = [oz_k[int(np.argmax(np.abs(Z.iloc[i].values)))] for i in range(len(Z))]
    ad = {"sure_dk": "süre", "kayit": "kayıt sayısı", "medyan_sn": "kayıt aralığı", "en_buyuk_sn": "en uzun boşluk", "bosluk_orani": "boşluk oranı",
          "ort_hiz_kn": "ortalama hız", "durma_dk": "durma", "length_m": "boy"}
    kat["neden"] = [ad[n] for n in neden]
    U = kat[aykiri].sort_values("puan", ascending=False)
    tablo_yaz(U[["passage_id", "gun", "length_m", "sure_dk", "ort_hiz_kn", "en_buyuk_sn", "egitime_uygun", "puan", "neden"]].head(12).round(3), "anomali_gecisler")
    print(f"Isolation Forest: {aykiri.sum()}/{len(kat)} aykırı; kalite filtresinin elediği oranı aykırılarda %{100 * (~U.egitime_uygun).mean():.0f}, "
          f"diğerlerinde %{100 * (~kat[~aykiri].egitime_uygun).mean():.0f}")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.scatter(kat.ort_hiz_kn[~aykiri], kat.en_buyuk_sn[~aykiri], s=34, color=MAVI, ec="white", lw=0.8, label=f"olağan ({(~aykiri).sum()})")
    ax.scatter(kat.ort_hiz_kn[aykiri], kat.en_buyuk_sn[aykiri], s=62, color=TURUNCU, ec="white", lw=0.8, marker="D", label=f"aykırı ({aykiri.sum()})")
    ax.set_yscale("log")
    ax.set_xlabel("Geçişin ortalama hızı (kn)")
    ax.set_ylabel("En uzun AIS boşluğu (sn)")
    ax.set_title("Tanker geçişlerinde aykırılar (Isolation Forest, 8 özellik)")
    ax.legend(loc="upper right")
    kaydet(fig, "anomali_gecisler")


# ------------------------------------------------------------------ 3. sonuç
def sinirla(d, rota, hiz, f):
    fark = float(np.clip(aci(rota, d["cog"]), -f["rota_degisim_max_derece"], f["rota_degisim_max_derece"]))
    return (d["cog"] + fark) % 360, float(np.clip(hiz, max(f["sog_min_kn"], d["sog"] - f["hiz_degisim_max_kn"]),
                                                  min(f["sog_max_kn"], d["sog"] + f["hiz_degisim_max_kn"])))


def baseline(s):
    """Örnek kaptan: 9,1 kn, eksene arctan(e / 300 m)."""
    b, dt, iz = s["baslangic"], s["adim_sn"], []
    d = {k: b[k] for k in ("ts", "lat", "lon", "cog", "sog")}
    while True:
        iz.append(d)
        if d["lat"] >= s["bitis"]["cikis_enlemi"] or d["ts"] + dt > s["t0_ts"] + s["bitis"]["max_sure_sn"]:
            return pd.DataFrame(iz)
        _, e, yon = EKSEN.s_e(d["lat"], d["lon"])
        rota, hiz = sinirla(d, (float(yon[0]) - math.degrees(math.atan(float(e[0]) / 300.0))) % 360, 9.1, s["fizik"])
        lat, lon = ilerlet(d["lat"], d["lon"], rota, hiz, dt)
        d = {"ts": d["ts"] + dt, "lat": float(lat), "lon": float(lon), "cog": rota, "sog": hiz}


def se(df):
    s, e, _ = EKSEN.s_e(df["lat"].values, df["lon"].values)
    s = np.maximum.accumulate(s)
    ilk = np.r_[True, np.diff(s) > 0]
    return s[ilk] / 1000, e[ilk], df["sog"].values[ilk].astype(float)


def sonuc():
    sys.path.insert(0, str(KOK))
    import kontrol
    satir, hareket = [], []
    for sid in ("acik_01", "acik_02", "acik_03"):
        s = json.loads((KOK / "senaryolar" / f"{sid}.json").read_text(encoding="utf-8"))
        izler = {"Gerçek": pd.DataFrame(s["gercek_iz"]), "Yapay kaptan": pd.read_csv(KOK / "cikti" / f"iz_{sid}.csv"), "Baseline": baseline(s)}
        renk = {"Gerçek": MUREKKEP, "Yapay kaptan": MAVI, "Baseline": TURUNCU}
        fig = plt.figure(figsize=(13, 6.2))
        ag = fig.add_gridspec(2, 2, width_ratios=[1, 2.1])
        h, ye, yv = fig.add_subplot(ag[:, 0]), fig.add_subplot(ag[0, 1]), fig.add_subplot(ag[1, 1])
        h.plot(EKSEN.lon, EKSEN.lat, color="#dddddd", lw=7, label="Eksen")
        for ad, iz in izler.items():
            ls = "--" if ad == "Baseline" else "-"
            S, E, V = se(iz)
            h.plot(iz["lon"], iz["lat"], color=renk[ad], ls=ls, lw=1.6, label=ad)
            ye.plot(S, E, color=renk[ad], ls=ls, label=ad)
            yv.plot(S, V, color=renk[ad], ls=ls)
            if ad != "Gerçek":
                m = kontrol.iz_metrikleri(iz, izler["Gerçek"])
                y = kontrol.en_yakin_gemi(s, iz)
                satir.append({"Senaryo": sid, "Kaptan": ad, "Yol (m)": round(m["yol_hatasi_m"], 1), "Zaman (sn)": round(m["zaman_hatasi_sn"], 1),
                              "Hız (kn)": round(m["hiz_hatasi_kn"], 2), "En yakın gemi (m)": round(y["mesafe_m"].min()),
                              "Karaya oturma": int(kontrol.HARITA.karaya_oturma_adimi(iz["lat"].values, iz["lon"].values))})
            # doğal hareket: 30 sn'lik adımlarda rota ve hız değişimi
            t = np.arange(iz["ts"].iloc[0], iz["ts"].iloc[-1], 30)
            g = iz[(iz["cog"] < 360) & (iz["sog"] < 102.2)]
            c = np.interp(t, g["ts"], np.unwrap(np.radians(g["cog"].astype(float))))
            hareket.append({"Senaryo": sid, "İz": ad, "Ort. |rota değişimi| (°/30 sn)": round(float(np.abs(np.degrees(np.diff(c))).mean()), 2),
                            "%95 |rota değişimi| (°)": round(float(np.percentile(np.abs(np.degrees(np.diff(c))), 95)), 1),
                            "Ort. |hız değişimi| (kn/30 sn)": round(float(np.abs(np.diff(np.interp(t, g["ts"], g["sog"].astype(float)))).mean()), 3),
                            "Hız aralığı (kn)": f"{g['sog'].quantile(0.05):.1f}-{g['sog'].quantile(0.95):.1f}"})
        h.set_aspect(1 / math.cos(math.radians(41.1)))
        h.set_title(f"{sid}: harita üzerinde iz")
        h.ticklabel_format(useOffset=False)
        h.locator_params(axis="x", nbins=4)
        h.legend(loc="upper left")
        ye.set_title("Eksenden yanal sapma e (m, sağ +)", pad=12)
        yv.set_title("Hız (kn)", pad=12)
        yv.set_xlabel("Eksen boyunca gidilen mesafe s (km)")
        ye.axhline(0, color="#c2c2c2", lw=1)
        yer_cizgileri(ye)
        yer_cizgileri(yv)
        kaydet(fig, f"iz_{sid}")
        gc.collect()
    tablo_yaz(pd.DataFrame(satir), "acik_senaryo_sonuclari")
    tablo_yaz(pd.DataFrame(hareket), "dogal_hareket")

    ozet = []
    for yol in sorted((KOK / "finaller").glob("final_*.json")):
        sid = yol.stem
        c = pd.read_csv(KOK / "cikti" / f"cpa_{sid}.csv")
        iz = pd.read_csv(KOK / "cikti" / f"iz_{sid}.csv")
        c["dk"] = c["ts"] / 60
        yak = c[c["tcpa_sn"] > 0]
        ozet.append({"Final": sid, "Süre (dk)": round(iz["ts"].iloc[-1] / 60, 1), "CPA satırı": len(c), "2 nm içinde gemi (ort.)": round(len(c) / len(iz), 1),
                     "En küçük öngörülen CPA (m)": round(yak["cpa_nm"].min() * 1852), "Anı (dk)": round(float(yak.loc[yak["cpa_nm"].idxmin(), "dk"]), 1),
                     "CPA<0,1 nm ve TCPA<6 dk adımı": int(yak[(yak.cpa_nm < 0.1) & (yak.tcpa_sn < 360)]["ts"].nunique())})
        # risk: CPA yakınlığı (0,5 nm) x TCPA yakınlığı (15 dk)
        yak = yak.assign(r=(1 - yak.cpa_nm / 0.5).clip(lower=0) * (1 - yak.tcpa_sn / 900).clip(lower=0))
        secili = yak.groupby("track_id")["r"].sum().nlargest(4).index      # riski en uzun süre taşıyanlar
        fig, eks = plt.subplots(2, 1, figsize=(12, 6.4), sharex=True)
        tum = np.arange(0, iz["ts"].iloc[-1] + 1, 30) / 60
        eks[0].plot(tum, yak.groupby("dk")["cpa_nm"].min().reindex(tum).values, color=GRI, lw=1.6, label="yaklaşan gemilerin en küçüğü")
        for tid, r in zip(secili, (MAVI, TURUNCU, TURKUAZ, SARI)):
            g = c[(c.track_id == tid)].set_index("dk").reindex(tum)
            g = g.where(g.tcpa_sn > 0)
            eks[0].plot(tum, g["cpa_nm"], color=r, label=f"gemi {tid}")
            eks[1].plot(tum, g["tcpa_sn"] / 60, color=r)
        eks[0].axhline(50 / 1852, color=KIRMIZI, lw=1.2, ls="--")
        eks[0].text(tum[-1], 50 / 1852, "50 m ", color=KIRMIZI, ha="right", va="bottom", fontsize=9.5)
        eks[0].set_ylim(0, 1)
        eks[1].set_ylim(0, 15)
        eks[0].set_title(f"{sid}: CPA'nın zamanla değişimi, en riskli 4 gemi (nm)")
        eks[1].set_title("Aynı gemilere TCPA (dk)")
        eks[1].set_xlabel("Geçişin başından beri geçen süre (dk)")
        eks[0].legend(ncol=5, loc="upper center", fontsize=9)
        kaydet(fig, f"cpa_{sid}")
    tablo_yaz(pd.DataFrame(ozet), "cpa_final_ozeti")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for ad in sys.argv[1:] or ("veri", "anomali", "sonuc"):
        print(f"== {ad}", flush=True)
        {"veri": veri, "anomali": anomali, "sonuc": sonuc}[ad]()
