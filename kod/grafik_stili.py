"""Analiz grafiklerinin ortak görünümü."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOK = Path(__file__).resolve().parent.parent
GRAFIK, TABLO = KOK / "sunum" / "grafikler", KOK / "sunum" / "tablolar"
MAVI, TURUNCU, TURKUAZ, SARI, PEMBE, YESIL, MOR = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"
KIRMIZI, GRI, MUREKKEP, SOLUK = "#dc3c3d", "#b5b5b5", "#191919", "#666666"

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 170, "font.size": 11, "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.7, "axes.axisbelow": True,
    "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": MUREKKEP,
    "axes.labelcolor": SOLUK, "xtick.color": SOLUK, "ytick.color": SOLUK, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "legend.fontsize": 10, "lines.linewidth": 2, "lines.solid_capstyle": "round",
})


def kaydet(fig, ad):
    GRAFIK.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(GRAFIK / f"{ad}.png", facecolor="white")
    plt.close(fig)
    print(f"  grafik: {ad}.png", flush=True)


def tablo_yaz(df, ad):
    TABLO.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLO / f"{ad}.csv", index=False, encoding="utf-8-sig")
    print(f"\n[{ad}]\n{df.to_string(index=False)}", flush=True)
