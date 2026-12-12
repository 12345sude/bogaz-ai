import numpy as np
import pandas as pd
from pyproj import Transformer, Geod

_UTM = Transformer.from_crs("EPSG:4326", "EPSG:32635", always_xy=True)
_GEOD = Geod(ellps="WGS84")
KNOT = 1852.0 / 3600.0          # 1 knot = 0,5144 m/s

def xy(lat, lon):
    x, y = _UTM.transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.asarray(x), np.asarray(y)

def _capraz(ux, uy, vx, vy):
    return ux * vy - uy * vx

class Eksen:
    def __init__(self, dosya):
        ref = pd.read_csv(dosya)
        self.lat = ref["lat"].to_numpy(float); self.lon = ref["lon"].to_numpy(float)
        rx, ry = xy(self.lat, self.lon)
        self.ax, self.ay = rx[:-1], ry[:-1]
        self.dx, self.dy = np.diff(rx), np.diff(ry)
        self.L = np.hypot(self.dx, self.dy)
        self.s0 = np.concatenate([[0], np.cumsum(self.L)[:-1]])
        self.uzunluk = self.L.sum()
        nx, ny = self.dy / self.L, -self.dx / self.L
        vx = np.concatenate([[nx[0]], nx[:-1] + nx[1:], [nx[-1]]])
        vy = np.concatenate([[ny[0]], ny[:-1] + ny[1:], [ny[-1]]])
        n = np.hypot(vx, vy); vx, vy = vx / n, vy / n
        self.v0x, self.v0y = vx[:-1], vy[:-1]
        self.wx, self.wy = np.diff(vx), np.diff(vy)
        self.a = -_capraz(self.dx, self.dy, self.wx, self.wy)
        az, _, _ = _GEOD.inv(self.lon[:-1], self.lat[:-1], self.lon[1:], self.lat[1:])
        self.yon = np.asarray(az) % 360
        yon_grid = np.degrees(np.arctan2(self.dx, self.dy))
        self.duzeltme = np.mean((self.yon - yon_grid + 180) % 360 - 180)

    def _dik(self, px, py):
        t = ((px - self.ax) * self.dx + (py - self.ay) * self.dy) / self.L**2
        t = np.clip(t, 0, 1)
        d = np.hypot(px - (self.ax + t * self.dx), py - (self.ay + t * self.dy))
        i = np.argmin(d, axis=1); n = np.arange(len(i))
        s = self.s0[i] + t[n, i] * self.L[i]
        e = -_capraz(self.dx[i], self.dy[i], px[:, 0] - self.ax[i], py[:, 0] - self.ay[i]) / self.L[i]
        return s, e, self.yon[i]

    def s_e(self, lat, lon):
        lat = np.atleast_1d(np.asarray(lat, float)); lon = np.atleast_1d(np.asarray(lon, float))
        px, py = xy(lat, lon); px = px[:, None]; py = py[:, None]
        Rx, Ry = px - self.ax, py - self.ay
        b = _capraz(Rx, Ry, self.wx, self.wy) - _capraz(self.dx, self.dy, self.v0x, self.v0y)
        c = _capraz(Rx, Ry, self.v0x, self.v0y)
        with np.errstate(divide="ignore", invalid="ignore"):
            disk = b**2 - 4 * self.a * c
            kok = np.sqrt(np.where(disk >= 0, disk, np.nan))
            q = -0.5 * (b + np.where(b >= 0, 1.0, -1.0) * kok)
            kokler = (q / self.a, c / q)
        n = np.arange(len(lat))
        en_abs = np.full(len(lat), np.inf)
        S = np.full(len(lat), np.nan); E = S.copy(); H = S.copy()
        for t in kokler:
            gecerli = np.isfinite(t) & (t >= -1e-9) & (t <= 1 + 1e-9)
            tt = np.where(gecerli, np.clip(t, 0, 1), 0.0)
            Nx, Ny = self.v0x + tt * self.wx, self.v0y + tt * self.wy
            e = ((Rx - tt * self.dx) * Nx + (Ry - tt * self.dy) * Ny) / np.hypot(Nx, Ny)
            e_abs = np.where(gecerli, np.abs(e), np.inf)
            j = np.argmin(e_abs, axis=1)
            iyi = e_abs[n, j] < en_abs
            en_abs = np.where(iyi, e_abs[n, j], en_abs)
            E = np.where(iyi, e[n, j], E)
            S = np.where(iyi, self.s0[j] + tt[n, j] * self.L[j], S)
            H = np.where(iyi, (np.degrees(np.arctan2(-Ny[n, j], Nx[n, j])) + self.duzeltme) % 360, H)
        eksik = np.isnan(S)
        if eksik.any():
            S[eksik], E[eksik], H[eksik] = self._dik(px[eksik], py[eksik])
        return S, E, H

def ilerlet(lat, lon, cog, sog, dt=30.0):
    """Gemiyi gerçek kuzeye göre COG yönünde, SOG (knot) hızıyla dt saniye ilerletir."""
    lon2, lat2, _ = _GEOD.fwd(lon, lat, cog, sog * KNOT * dt)
    return lat2, lon2
