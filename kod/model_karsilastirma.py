"""
Model karşılaştırması ve hiperparametre analizi.

    python kod/model_karsilastirma.py        (paketin kök klasöründe, birkaç dakika)

Bütün modeller aynı girdiyi (girişte bilinen 13 özellik) alır ve Boğaz boyunca 100 m aralıklı yanal konumu
e(s) ve hızı v(s) tahmin eder. Ölçüm 8 katlı çapraz doğrulamadır; aynı gemi hem eğitimde hem testte bulunmaz,
açık senaryoların üç geçişi hiç kullanılmaz. Zaman hatası, hız profilinden hesaplanan varış zamanı farkıdır.
Sonuç: sunum/tablolar/ ve sunum/grafikler/.
"""
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor

from grafik_stili import GRI, KOK, MAVI, MUREKKEP, SOLUK, TURUNCU, kaydet, plt, tablo_yaz
from profil_model import ALFA, IZGARA, veri_hazirla

warnings.filterwarnings("ignore")
KNOT = 1852.0 / 3600.0


class Sabit:
    """Baseline'ın karşılığı: eksen üzerinde, 9,1 kn."""
    def fit(self, X, Y):
        self.y = np.r_[np.zeros(len(IZGARA)), np.full(len(IZGARA), 9.1)]
        return self

    def predict(self, X):
        return np.tile(self.y, (len(X), 1))


class Ortalama(Sabit):
    def fit(self, X, Y):
        self.y = Y.mean(0)
        return self


class Bilesenli:
    """Profili 12 temel bileşene indirip tahmin eder: 544 ayrı çıktı öğrenemeyen modeller için."""
    def __init__(self, model):
        self.model = model

    def fit(self, X, Y):
        self.olcek = np.r_[np.full(len(IZGARA), Y[:, :len(IZGARA)].std()), np.full(len(IZGARA), Y[:, len(IZGARA):].std())]
        self.pca = PCA(12, random_state=0).fit(Y / self.olcek)
        Z = self.pca.transform(Y / self.olcek)
        self.z = Z.std(0)
        self.model.fit(X, Z / self.z)
        return self

    def predict(self, X):
        return self.pca.inverse_transform(self.model.predict(X) * self.z) * self.olcek


def lgbm():
    from lightgbm import LGBMRegressor
    return Bilesenli(MultiOutputRegressor(LGBMRegressor(n_estimators=120, learning_rate=0.04, num_leaves=7,
                                                        min_child_samples=20, random_state=42, n_jobs=1, verbose=-1)))


def mlp():
    return Bilesenli(MLPRegressor((32,), alpha=10.0, max_iter=600, early_stopping=True, random_state=42))


MODELLER = {
    "Eksen + 9,1 kn (baseline)": (Sabit, "-"),
    "Ortalama profil": (Ortalama, "-"),
    "Ridge (seçilen)": (lambda: Ridge(ALFA), f"alfa={ALFA:g}"),
    "k-en yakın komşu": (lambda: KNeighborsRegressor(20, weights="distance"), "k=20, uzaklık ağırlıklı"),
    "Rastgele orman": (lambda: RandomForestRegressor(200, min_samples_leaf=5, max_features=0.5, random_state=42, n_jobs=2),
                       "200 ağaç, yaprak>=5"),
    "LightGBM": (lgbm, "120 ağaç, 7 yaprak, hız 0,04"),
    "MLP (sinir ağı)": (mlp, "32 nöron, alfa=10, erken durdurma"),
}


def capraz(kur, X, Y, gemi):
    """Görülmemiş gemilerde tahmin. Doldurma ve ölçekleme yalnızca eğitim katından öğrenilir."""
    T = np.zeros_like(Y)
    for a, b in GroupKFold(8).split(X, groups=gemi):
        med = np.nanmedian(X[a], axis=0)
        Xa, Xb = np.where(np.isnan(X[a]), med, X[a]), np.where(np.isnan(X[b]), med, X[b])
        ort, std = Xa.mean(0), Xa.std(0) + 1e-9
        T[b] = kur().fit((Xa - ort) / std, Y[a]).predict(np.clip((Xb - ort) / std, -3, 3))
    return T


def hatalar(T, Y):
    """Geçiş başına yol (m), zaman (sn) ve hız (kn) hatası."""
    n = len(IZGARA)
    varis = lambda v: np.cumsum(100.0 / (np.clip(v, 3.0, 14.0) * KNOT), axis=1)  # noqa: E731
    return (np.abs(T[:, :n] - Y[:, :n]).mean(1), np.abs(varis(T[:, n:]) - varis(Y[:, n:])).mean(1),
            np.abs(T[:, n:] - Y[:, n:]).mean(1))


def main():
    X, E, V, gemi = veri_hazirla(KOK / "veri", KOK / "senaryolar")
    Y = np.hstack([E, V])
    print(f"{len(X)} geçiş, {len(set(gemi))} farklı gemi, {X.shape[1]} özellik", flush=True)

    satir, ham = [], {}
    for ad, (kur, ayar) in MODELLER.items():
        t = time.time()
        ham[ad] = h = hatalar(capraz(kur, X, Y, gemi), Y)
        satir.append({"Model": ad, "Ayar": ayar, "Yol (m)": round(h[0].mean(), 1), "Zaman (sn)": round(h[1].mean(), 1),
                      "Hız (kn)": round(h[2].mean(), 3), "Süre (sn)": round(time.time() - t, 1)})
        print(satir[-1], flush=True)
    tablo = pd.DataFrame(satir)
    secilen = ham["Ridge (seçilen)"]
    rng = np.random.default_rng(0)                              # Ridge ile fark: geçiş üzerinden bootstrap %95 aralık
    for j, k in enumerate(("Yol (m)", "Zaman (sn)", "Hız (kn)")):
        ar = []
        for ad in tablo["Model"]:
            f = ham[ad][j] - secilen[j]
            o = np.percentile(rng.choice(f, (2000, len(f))).mean(1), [2.5, 97.5])
            ar.append("-" if ad.startswith("Ridge") else f"[{o[0]:+.2f}, {o[1]:+.2f}]")
        tablo[f"{k} Ridge'e göre fark %95"] = ar
    tablo_yaz(tablo, "model_karsilastirma")

    fig, eks = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, k, b in zip(eks, ("Yol (m)", "Zaman (sn)", "Hız (kn)"), ("Yol hatası (m)", "Zaman hatası (sn)", "Hız hatası (kn)")):
        renk = [MAVI if "seçilen" in a else GRI for a in tablo["Model"]]
        ax.barh(tablo["Model"], tablo[k], color=renk, height=0.62)
        for i, v in enumerate(tablo[k]):
            ax.text(v, i, f" {v:.2f}" if "kn" in k else f" {v:.0f}", va="center", color=MUREKKEP, fontsize=10)
        ax.set_title(b)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, tablo[k].max() * 1.17)
    eks[0].invert_yaxis()
    kaydet(fig, "model_karsilastirma")

    izgaralar = {
        "Ridge: alfa": [(a, lambda a=a: Ridge(a)) for a in (0.1, 1, 3, 10, 30, 100, 300, 1000)],
        "k-en yakın komşu: k": [(k, lambda k=k: KNeighborsRegressor(k, weights="distance")) for k in (3, 5, 10, 20, 40, 80)],
        "Rastgele orman: yaprakta en az örnek": [(m, lambda m=m: RandomForestRegressor(
            100, min_samples_leaf=m, max_features=0.5, random_state=42, n_jobs=2)) for m in (2, 5, 10, 20, 40)],
    }
    hiper = []
    for ad, liste in izgaralar.items():
        for deger, kur in liste:
            h = hatalar(capraz(kur, X, Y, gemi), Y)
            hiper.append({"Hiperparametre": ad, "Değer": deger, "Yol (m)": round(h[0].mean(), 2),
                          "Zaman (sn)": round(h[1].mean(), 2), "Hız (kn)": round(h[2].mean(), 4)})
    hiper = pd.DataFrame(hiper)
    tablo_yaz(hiper, "hiperparametre")
    fig, eks = plt.subplots(2, 3, figsize=(13, 5.6), sharey="row")
    for i, (ad, g) in enumerate(hiper.groupby("Hiperparametre", sort=False)):
        for ax, k in ((eks[0, i], "Yol (m)"), (eks[1, i], "Hız (kn)")):
            ax.plot(g["Değer"], g[k], color=MAVI, marker="o", ms=6)
            ax.set_xscale("log")
            ax.set_xticks(g["Değer"], [f"{v:g}" for v in g["Değer"]])
            ax.minorticks_off()
        eks[0, i].set_title(ad)
        if ad.startswith("Ridge"):
            for ax, k in ((eks[0, i], "Yol (m)"), (eks[1, i], "Hız (kn)")):
                s = g[g["Değer"] == ALFA].iloc[0]
                ax.plot([ALFA], [s[k]], "o", ms=12, mfc="none", mec=TURUNCU, mew=2)
            eks[0, i].annotate("kullanılan değer", (ALFA, g[g["Değer"] == ALFA]["Yol (m)"].iloc[0]), textcoords="offset points",
                               xytext=(0, 16), ha="center", color=SOLUK, fontsize=9.5)
    eks[0, 0].set_ylabel("Yol hatası (m)")
    eks[1, 0].set_ylabel("Hız hatası (kn)")
    kaydet(fig, "hiperparametre")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
