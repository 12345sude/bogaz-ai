"""
BOĞAZ-AI v5.0 | Final Yarışma Sunucusu & Otomatik Anomali Avcısı (FastAPI)
---------------------------------------------------------------------------
1. 53 günlük ais_*.json dosyalarını tarar, gerçek anomalileri (AIS karartma/gap,
   TSS ters yön ihlali, aşırı hız, ani ROT, fizik-dışı GPS sıçraması) bulur.
2. Eğitilmiş LightGBM modelini (bogaz_ai_captain.pkl) yükler, tarihsel AIS rotalarını
   araştırma amaçlı simüle eder ve geometrik rota sapması ölçümlerini sunar.
   Bu sunucu gerçek gemi seyrüseferinde kullanılmak üzere tasarlanmamıştır.
"""

import base64
import glob
import gzip
import json
import math
import os
import subprocess
import sys
from threading import Lock
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Thread
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import shapely
import shapely.geometry
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from bogaz_ai_train_and_predict import (
    angle_diff_deg,
    compute_official_channel_features,
    haversine_m,
    predict_safe_action,
    train_captain_model,
)

app = FastAPI(title="BOGAZ-AI Historical AIS Research Simulator (Non-Navigational)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "bogaz_ai_captain.pkl"
DATA_DIR = "./ais_data"
HTML_PATH = "bogaz_ai_istanbul_3d_simulator_v6.html"

MODEL_BUNDLE = None
ANOMALY_CATALOG: List[Dict[str, Any]] = []
REAL_TANKER_CATALOG: List[Dict[str, Any]] = []
SIMULATION_LOCK = Lock()
SCAN_DONE = False

# Senaryo oynatma: hazır izler cikti/ klasöründen, yoksa sim_onbellek/ klasöründen okunur
KOK = Path(__file__).resolve().parent
ONBELLEK = KOK / "sim_onbellek"
SCENARIO_LOCK = Lock()
SCENARIO_CACHE: Dict[str, tuple] = {}


# ==============================================================================
# 1. GERÇEK 53 GÜNLÜK AIS VERİSİNDEN ANOMALİ AVCISI & TANKER KATALOĞU ÇIKARICI
# ==============================================================================
def scan_tanker_tracks(data_dir: str = DATA_DIR, max_files: int = 53):
    """Güney->Kuzey tanker geçişlerinden bir örnek katalog çıkarır."""
    files = sorted(glob.glob(os.path.join(data_dir, "**", "ais_*.json"), recursive=True))[:max_files]
    tankers = []

    for fpath in files:
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            continue

        day_str = payload.get("date", os.path.basename(fpath))
        for v in payload.get("vessels", []):
            pos = v.get("positions", [])
            if len(pos) < 12:
                continue

            df = pd.DataFrame(pos).sort_values("ts").drop_duplicates("ts")
            for column in ("ts", "lat", "lon", "sog", "cog", "heading", "rot_deg_min"):
                if column in df.columns:
                    df[column] = pd.to_numeric(df[column], errors="coerce")
            df = df.dropna(subset=["ts", "lat", "lon"])
            df = df[df["lat"].between(40.96, 41.25) & df["lon"].between(28.96, 29.19)].reset_index(drop=True)
            if len(df) < 12:
                continue

            df["sog"] = df["sog"].fillna(8.0) if "sog" in df.columns else 8.0
            df["cog"] = df["cog"].fillna(0.0) if "cog" in df.columns else 0.0
            df["heading"] = df["heading"].fillna(df["cog"]) if "heading" in df.columns else df["cog"]
            df["rot_deg_min"] = df["rot_deg_min"].fillna(0.0) if "rot_deg_min" in df.columns else 0.0

            track_id = str(v.get("track_id"))
            ship_type = int(v.get("ship_type") or 0)
            length_m = float(v.get("length_m") or (v.get("a", 80) + v.get("b", 20)))
            beam_m = float(v.get("beam_m") or (v.get("c", 10) + v.get("d", 10)))

            # Geçerli değer temizliği
            df.loc[(df["sog"] >= 102.2) | (df["sog"] < 0), "sog"] = np.nan
            df["sog"] = df["sog"].interpolate(limit_direction="both").fillna(8.0)
            df.loc[(df["heading"] == 511) | (df["heading"] < 0) | (df["heading"] > 360), "heading"] = df["cog"]

            # Gerçek Güney -> Kuzey Tanker Geçişlerini Kaydet (Kaptan Benzerlik Referansı için)
            if (80 <= ship_type <= 89) and (df["lat"].iloc[-1] - df["lat"].iloc[0] > 0.14) and len(tankers) < 25:
                tankers.append({
                    "catalog_id": f"TANKER-{day_str}-{track_id}",
                    "date": day_str,
                    "track_id": track_id,
                    "length_m": length_m,
                    "beam_m": beam_m,
                    "draft_m": float(v.get("draft_m") or 13.5),
                    "a": float(v.get("a") or length_m * 0.8),
                    "b": float(v.get("b") or length_m * 0.2),
                    "c": float(v.get("c") or beam_m * 0.5),
                    "d": float(v.get("d") or beam_m * 0.5),
                    "positions": df[["ts", "lat", "lon", "sog", "cog", "heading"]].iloc[::2].head(140).to_dict("records"),
                })

    return tankers


# ==============================================================================
# 2. TARİHSEL ROTA SİMÜLASYONU & GEOMETRİK TEST ÖLÇÜMLERİ
# ==============================================================================
def distance_to_reference_route_m(
    lat: float,
    lon: float,
    reference_positions: List[Dict[str, Any]],
) -> float:
    """Return shortest planar distance from a point to the observed route polyline."""
    if len(reference_positions) == 1:
        point = reference_positions[0]
        return float(haversine_m(lat, lon, point["lat"], point["lon"]))

    scale_x = 111320.0 * math.cos(math.radians(lat))
    min_distance = float("inf")
    for start, end in zip(reference_positions, reference_positions[1:]):
        x1 = (float(start["lon"]) - lon) * scale_x
        y1 = (float(start["lat"]) - lat) * 111320.0
        x2 = (float(end["lon"]) - lon) * scale_x
        y2 = (float(end["lat"]) - lat) * 111320.0
        dx, dy = x2 - x1, y2 - y1
        segment_sq = dx * dx + dy * dy
        fraction = 0.0 if segment_sq == 0 else float(np.clip(-(x1 * dx + y1 * dy) / segment_sq, 0.0, 1.0))
        distance = math.hypot(x1 + fraction * dx, y1 + fraction * dy)
        min_distance = min(min_distance, distance)
    return min_distance


def simulate_ai_captain_rollout(
    reference_positions: List[Dict[str, Any]],
    vessel_specs: Dict[str, float],
    surrounding_vessels: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Historical AIS trace üzerinde araştırma amaçlı model tahmini üretir.
    Route deviation is measured against the observed route polyline. Collision
    and under-keel-clearance outcomes are not evaluated.
    """
    if not reference_positions:
        raise ValueError("Referans konum listesi boş.")

    p0 = reference_positions[0]
    lat = float(p0["lat"])
    lon = float(p0["lon"])
    sog = float(p0.get("sog") or 10.0)
    cog = float(p0.get("cog") or 15.0)
    hdg = float(p0.get("heading") or cog)

    ai_track = []
    route_errors_m = []
    speed_errors_kn = []

    steps = min(400, len(reference_positions))
    reference_times = [
        float(position["ts"])
        for position in reference_positions
        if position.get("ts") is not None
    ]
    time_deltas = np.diff(reference_times)
    positive_deltas = time_deltas[time_deltas > 0]
    dt_sec = float(np.clip(np.median(positive_deltas), 5.0, 300.0)) if len(positive_deltas) else 25.0
    min_encounter_separation_m = None
    timed_neighbor_tracks = []
    for vessel in surrounding_vessels or []:
        timed_positions = []
        for position in vessel.get("positions", []):
            try:
                ts = float(position["ts"])
                neighbor_lat = float(position["lat"])
                neighbor_lon = float(position["lon"])
            except (KeyError, TypeError, ValueError):
                continue
            if not (math.isfinite(ts) and math.isfinite(neighbor_lat) and math.isfinite(neighbor_lon)):
                continue
            if not (40.0 <= neighbor_lat <= 42.0 and 28.0 <= neighbor_lon <= 30.0):
                continue
            timed_positions.append((ts, position, neighbor_lat, neighbor_lon))
        timed_positions.sort(key=lambda item: item[0])
        if timed_positions:
            timed_neighbor_tracks.append((
                np.asarray([item[0] for item in timed_positions], dtype=float),
                timed_positions,
            ))

    for step in range(steps):
        ref_idx = step
        ref_p = reference_positions[ref_idx]

        # Compare only AIS positions recorded at approximately the same UTC time.
        nearest_separation_m = None
        neighbors_at_step = []
        target_ts = float(p0.get("ts", 0.0)) + step * dt_sec
        for neighbor_times, timed_positions in timed_neighbor_tracks:
            insert_at = int(np.searchsorted(neighbor_times, target_ts))
            candidate_indexes = [
                index for index in (insert_at - 1, insert_at)
                if 0 <= index < len(timed_positions)
            ]
            if not candidate_indexes:
                continue
            nearest_index = min(
                candidate_indexes,
                key=lambda index: abs(timed_positions[index][0] - target_ts),
            )
            ts, position, neighbor_lat, neighbor_lon = timed_positions[nearest_index]
            if abs(ts - target_ts) > 120.0:
                continue

            d_m = float(haversine_m(lat, lon, neighbor_lat, neighbor_lon))
            nearest_separation_m = d_m if nearest_separation_m is None else min(nearest_separation_m, d_m)
            try:
                neighbor_sog = float(position.get("sog"))
                neighbor_cog = float(position.get("cog"))
            except (TypeError, ValueError):
                continue
            if not (
                math.isfinite(neighbor_sog) and 0.0 <= neighbor_sog < 102.2
                and math.isfinite(neighbor_cog) and 0.0 <= neighbor_cog < 360.0
            ):
                continue
            neighbors_at_step.append({
                "lat": neighbor_lat,
                "lon": neighbor_lon,
                "sog": neighbor_sog,
                "cog": neighbor_cog,
            })

        if nearest_separation_m is not None:
            min_encounter_separation_m = (
                nearest_separation_m
                if min_encounter_separation_m is None
                else min(min_encounter_separation_m, nearest_separation_m)
            )

        state = {
            "lat": lat,
            "lon": lon,
            "sog": sog,
            "heading": hdg,
            "cog": cog,
            "length_m": vessel_specs.get("length_m", 245.0),
            "beam_m": vessel_specs.get("beam_m", 42.0),
            "draft_m": vessel_specs.get("draft_m", 14.2),
            "est_current_kn": 0.0,
        }

        if MODEL_BUNDLE is not None:
            neighbors_df = pd.DataFrame(neighbors_at_step) if neighbors_at_step else None
            action = predict_safe_action(MODEL_BUNDLE, state, neighbors_df=neighbors_df)
            next_cog = action["recommended_cog"]
            next_sog = action["recommended_sog"]
            status = action["heuristic_override"]
        else:
            # Model henüz eğitilmemişse saf TSS merkez hattı takipçisi
            _, xt, ch_brg = compute_official_channel_features(np.array([lat]), np.array([lon]))
            corr = np.clip((30.0 - float(xt[0])) * 0.25, -12.0, 12.0)
            next_cog = (float(ch_brg[0]) + corr + 360.0) % 360.0
            next_sog = 10.2
            status = "TSS_GEOMETRIC_FALLBACK"

        # TSS geometrisiyle düşük ivmeli izleme stabilizasyonu.
        # Model çıkışını doğrudan geçersiz kılmaz; kanal eksenine hafifçe çekerek
        # Türk Boğazı daralarında ani yön sapmalarını bastırır.
        _, xt_now, channel_brg_now = compute_official_channel_features(
            np.array([lat]), np.array([lon])
        )
        channel_correction = angle_diff_deg(float(channel_brg_now[0]), next_cog)
        if abs(float(xt_now[0])) > 110.0 or abs(float(xt_now[0])) < 10.0:
            channel_correction *= 0.65
        else:
            channel_correction *= 0.35
        next_cog = (next_cog + channel_correction + 360.0) % 360.0

        # Kinematik ilerleme
        dist_m = (next_sog * 0.514444) * dt_sec
        rad = math.radians(next_cog)
        lat += (dist_m * math.cos(rad)) / 111320.0
        lon += (dist_m * math.sin(rad)) / (111320.0 * math.cos(math.radians(lat)))
        sog = next_sog
        cog = next_cog
        hdg = (cog - 2.5 + 360.0) % 360.0

        route_errors_m.append(distance_to_reference_route_m(lat, lon, reference_positions))
        speed_errors_kn.append(abs(sog - float(ref_p.get("sog") or sog)))

        ai_track.append({
            "step": step,
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "sog": round(sog, 2),
            "cog": round(cog, 2),
            "heading": round(hdg, 2),
            "heuristic_override": status,
        })

        if lat >= 41.245:
            break

    rmse_m = float(np.sqrt(np.mean(np.square(route_errors_m)))) if route_errors_m else 0.0
    mae_route_m = float(np.mean(route_errors_m)) if route_errors_m else 0.0
    mae_sog = float(np.mean(speed_errors_kn)) if speed_errors_kn else 0.0

    return {
        "ai_trajectory": ai_track,
        "reference_trajectory": reference_positions[:len(ai_track)],
        "metrics": {
            "route_cross_track_rmse_m": round(rmse_m, 1),
            "route_cross_track_mae_m": round(mae_route_m, 1),
            "speed_mae_kn": round(mae_sog, 2),
            "min_ais_center_separation_nm": (
                round(min_encounter_separation_m / 1852.0, 3)
                if min_encounter_separation_m is not None
                else None
            ),
            "collision_assessment": "not_evaluated_no_hull_collision_model",
            "grounding_assessment": "not_evaluated_no_bathymetry",
        },
    }


# ==============================================================================
# 3. YARIŞMA SENARYOLARI (senaryolar/ ve finaller/)
# ==============================================================================
def scenario_files() -> Dict[str, Path]:
    return {p.stem: p for d in ("senaryolar", "finaller") for p in sorted((KOK / d).glob("*.json"))}


def _track_file(sid: str, scenario_path: Path) -> Path:
    """Yapay kaptanın izi. Hazır değilse kod/calistir.py ile üretilir (yaklaşık 15 sn)."""
    for folder in (KOK / "cikti", ONBELLEK):
        if (folder / f"iz_{sid}.csv").exists():
            return folder / f"iz_{sid}.csv"
    done = subprocess.run(
        [sys.executable, str(KOK / "kod" / "calistir.py"), str(scenario_path), str(ONBELLEK)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if done.returncode != 0:
        raise RuntimeError(f"calistir.py başarısız: {done.stderr[-400:]}")
    return ONBELLEK / f"iz_{sid}.csv"


def _build_scenario(sid: str, path: Path, track_path: Path) -> Dict[str, Any]:
    import kontrol  # resmi puanlama ölçümleri; ilk kullanımda haritayı yükler

    s = json.loads(path.read_text(encoding="utf-8"))
    track = pd.read_csv(track_path)
    last_ts = float(track["ts"].iloc[-1])

    vessels: Dict[int, Dict[str, Any]] = {}
    for rec in sorted(s["trafik"], key=lambda x: x["ts"]):   # kararlı sıralama: aynı ts'de dosya sırası korunur
        if rec["ts"] > last_ts or abs(rec["lat"]) > 90 or abs(rec["lon"]) > 180:
            continue
        v = vessels.setdefault(rec["track_id"], {
            "id": rec["track_id"], "tip": rec.get("ship_type"), "boy": rec.get("length_m"), "k": [],
        })
        v["k"].append([rec["ts"], rec["lat"], rec["lon"], rec["sog"], rec["cog"]])

    nearest = kontrol.en_yakin_gemi(s, track)
    metrics = {
        "karaya_oturma_adim": int(kontrol.HARITA.karaya_oturma_adimi(track["lat"].values, track["lon"].values)),
        "en_yakin_m": round(float(nearest["mesafe_m"].min())) if len(nearest) else None,
        "carpisma_adim": int((nearest["mesafe_m"] < kontrol.CARPISMA_M).sum()),
    }
    reference = []
    if s.get("gercek_iz"):
        m = kontrol.iz_metrikleri(track, pd.DataFrame(s["gercek_iz"]))
        metrics.update(yol_hatasi_m=round(m["yol_hatasi_m"], 1), zaman_hatasi_sn=round(m["zaman_hatasi_sn"], 1),
                       hiz_hatasi_kn=round(m["hiz_hatasi_kn"], 2))
        reference = [[g["ts"], g["lat"], g["lon"], g["sog"]] for g in s["gercek_iz"]]
    return {
        "id": sid, "tur": s.get("tur"), "gemi": s["gemi"], "cpa_kontrol": s["cpa_kontrol"],
        "iz": track[["ts", "lat", "lon", "sog", "cog"]].values.tolist(),
        "gercek_iz": reference, "trafik": list(vessels.values()), "metrikler": metrics,
    }


def scenario_payload(sid: str) -> bytes:
    """Senaryonun gzip'li JSON'u. Bellekte ve sim_onbellek/ içinde saklanır, kaynak değişirse yenilenir."""
    path = scenario_files()[sid]
    with SCENARIO_LOCK:
        track_path = _track_file(sid, path)
        stamp = max(p.stat().st_mtime for p in (path, track_path, KOK / "kontrol.py", Path(__file__)))
        cached = SCENARIO_CACHE.get(sid)
        if cached and cached[0] >= stamp:
            return cached[1]
        disk = ONBELLEK / f"{sid}.json.gz"
        if disk.exists() and disk.stat().st_mtime >= stamp:
            body = disk.read_bytes()
        else:
            data = json.dumps(_build_scenario(sid, path, track_path), ensure_ascii=False, separators=(",", ":"))
            body = gzip.compress(data.encode("utf-8"), 5)
            ONBELLEK.mkdir(exist_ok=True)
            disk.write_bytes(body)
        SCENARIO_CACHE[sid] = (stamp, body)
        return body


DEMO_TRACK = 999999


def _metre(lat1, lon1, lat2, lon2):
    return np.hypot((lat2 - lat1) * 111050.0, (lon2 - lon1) * 111320.0 * math.cos(math.radians(41.1)))


def wrong_way_payload(sid: str) -> bytes:
    """
    DEMO: senaryoya, tankerin kendi izi üzerinden ters yönde gelen yapay bir gemi eklenir ve yapay kaptan
    (kod/calistir.py) bu trafikle baştan çalıştırılır. Sonuç sim_onbellek/ içinde kalır, teslim dosyalarına karışmaz.
    """
    name = f"demo_serit_{sid}"
    source, disk = scenario_files()[sid], ONBELLEK / f"{name}.json.gz"
    with SCENARIO_LOCK:
        base_path = _track_file(sid, source)
        stamp = max(p.stat().st_mtime for p in (source, base_path, KOK / "kod" / "calistir.py", Path(__file__)))
        if disk.exists() and disk.stat().st_mtime >= stamp:
            return disk.read_bytes()

        base = pd.read_csv(base_path)
        i = int((base["lat"] >= 41.10).idxmax())
        start_ts = int(base["ts"].iloc[i])
        along = np.r_[0, np.cumsum(_metre(base["lat"].values[:-1], base["lon"].values[:-1],
                                          base["lat"].values[1:], base["lon"].values[1:]))]
        t = np.arange(0, 600, 10)
        s_m = along[i] + 2800 - 9.0 * 1852 / 3600 * t                    # 2,8 km önde, 9 kn ile karşıdan
        lat, lon = np.interp(s_m, along, base["lat"]), np.interp(s_m, along, base["lon"])
        dlat = np.interp(s_m - 20, along, base["lat"]) - lat
        dlon = (np.interp(s_m - 20, along, base["lon"]) - lon) * math.cos(math.radians(41.1))
        cog = np.degrees(np.arctan2(dlon, dlat)) % 360
        s = json.loads(source.read_text(encoding="utf-8"))
        s["senaryo_id"] = name
        s["trafik"] = sorted(s["trafik"] + [{
            "track_id": DEMO_TRACK, "ts": start_ts + int(dt), "lat": round(float(la), 6), "lon": round(float(lo), 6),
            "sog": 9.0, "cog": round(float(c), 1), "heading": round(float(c)), "rot_raw": 0.0, "rot_deg_min": 0.0,
            "ship_type": 70, "length_m": 120, "beam_m": 18, "draft_m": 6.0,
        } for dt, la, lo, c in zip(t, lat, lon, cog)], key=lambda p: p["ts"])
        scenario_json, track_path = ONBELLEK / f"{name}.json", ONBELLEK / f"iz_{name}.csv"
        scenario_json.write_text(json.dumps(s), encoding="utf-8")
        track_path.unlink(missing_ok=True)
        data = _build_scenario(name, scenario_json, _track_file(name, scenario_json))
        scenario_json.unlink()

        seconds = np.arange(0, 591)                                      # adım aralarında da, saniye saniye

        def closest(track):
            return round(float(_metre(*(np.interp(start_ts + seconds, track["ts"], track[k]) for k in ("lat", "lon")),
                                      np.interp(seconds, t, lat), np.interp(seconds, t, lon)).min()))

        data["demo"] = {"taban": sid, "baslangic_ts": start_ts, "kacmasa_m": closest(base),
                        "kaptan_m": closest(pd.read_csv(track_path))}
        data["metrikler"] = {k: data["metrikler"][k] for k in ("karaya_oturma_adim", "en_yakin_m", "carpisma_adim")}
        body = gzip.compress(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), 5)
        disk.write_bytes(body)
        return body


def _build_chart() -> Dict[str, Any]:
    """veri/statik_harita.geojson'u 2D harita için katmanlara ayırır ve yaklaşık 3 m toleransla sadeleştirir."""
    import shapely
    from shapely.geometry import shape

    tol = 3e-5
    features = json.loads((KOK / "veri" / "statik_harita.geojson").read_text(encoding="utf-8"))["features"]
    coverage = json.loads((KOK / "veri" / "harita_kapsami.geojson").read_text(encoding="utf-8"))["features"]

    def coords(line):
        return [[round(x, 5), round(y, 5)] for x, y in shapely.get_coordinates(line)]

    def rings(geom):
        return [coords(ring) for part in shapely.get_parts(shapely.simplify(geom, tol))
                for ring in shapely.get_rings(part)]

    def pick(name, kind):
        return [(shape(f["geometry"]), f["properties"]) for f in features
                if f["properties"]["nesne"] == name and f["geometry"]["type"] == kind]

    def merged(items):
        return rings(shapely.union_all(shapely.make_valid([g for g, _ in items])))

    limits = (5, 10, 20, 50, 1e9)
    by_depth = {limit: [] for limit in limits}
    for item in pick("DEPARE", "Polygon"):
        by_depth[next(x for x in limits if item[1]["DRVAL2"] <= x)].append(item)
    lanes = [{"yon": q.get("ORIENT"), "merkez": coords(g.representative_point())[0], "alan": rings(g)}
             for g, q in pick("TSSLPT", "Polygon")]
    return {
        "derinlik": [merged(by_depth[x]) if by_depth[x] else [] for x in limits],
        "kara": merged(pick("LNDARE", "Polygon")),
        "es_derinlik": [coords(shapely.simplify(g, tol)) for g, _ in pick("DEPARE", "LineString")],
        "kopru": [rings(g) for g, _ in pick("BRIDGE", "Polygon")],
        "kopru_hat": [coords(g) for g, _ in pick("BRIDGE", "LineString")],
        "serit": lanes,
        "ayirim": [x for g, _ in pick("TSEZNE", "Polygon") for x in rings(g)],
        "ayirim_hat": [coords(g) for g, _ in pick("TSELNE", "LineString")],
        "serit_sinir": [coords(g) for g, _ in pick("TSSBND", "LineString")],
        "kapsam": [x for f in coverage for x in rings(shape(f["geometry"]))],
    }


def _build_coast_grid() -> Dict[str, Any]:
    """
    3D arazi için kıyıya işaretli uzaklık ızgarası (m; kara +, deniz -), yaklaşık 52 m aralıklı.
    Haritanın kapsamadığı hücreler en yakın kapsanan hücrenin kara/deniz değerini alır.
    """
    import shapely
    from scipy.ndimage import distance_transform_edt
    from shapely.geometry import shape

    features = json.loads((KOK / "veri" / "statik_harita.geojson").read_text(encoding="utf-8"))["features"]
    coverage = json.loads((KOK / "veri" / "harita_kapsami.geojson").read_text(encoding="utf-8"))["features"]
    land = shapely.union_all([shape(f["geometry"]) for f in features
                              if f["properties"]["nesne"] == "LNDARE" and f["geometry"]["type"] == "Polygon"])
    covered = shapely.union_all([shape(f["geometry"]) for f in coverage])
    shapely.prepare([land, covered])

    fine, every = 13.0, 4                                   # hesap 13 m, çıktı 52 m aralıklı
    lon0, lon1, lat0, lat1 = 28.885, 29.235, 40.912, 41.288
    dlat, dlon = fine / 111050.0, fine / (111320.0 * math.cos(math.radians(41.1)))
    lons, lats = np.arange(lon0, lon1, dlon), np.arange(lat0, lat1, dlat)
    gx, gy = np.meshgrid(lons, lats)
    inside = shapely.contains_xy(covered, gx.ravel(), gy.ravel()).reshape(gx.shape)
    is_land = shapely.contains_xy(land, gx.ravel(), gy.ravel()).reshape(gx.shape)
    nearest = distance_transform_edt(~inside, return_distances=False, return_indices=True)
    is_land = is_land[tuple(nearest)]
    distance = np.where(is_land, distance_transform_edt(is_land) - 0.5, 0.5 - distance_transform_edt(~is_land)) * fine
    grid = np.clip(distance[::every, ::every], -30000, 30000).astype("<i2")
    return {
        "lon0": lon0, "lat0": lat0, "dlon": dlon * every, "dlat": dlat * every,
        "nx": grid.shape[1], "ny": grid.shape[0], "uzaklik_m": base64.b64encode(grid.tobytes()).decode("ascii"),
    }


def map_payload(name: str, build) -> bytes:
    """Haritadan türetilen veriyi bir kez hesaplar, sim_onbellek/ içinde saklar."""
    disk = ONBELLEK / f"{name}.json.gz"
    stamp = max((KOK / "veri" / "statik_harita.geojson").stat().st_mtime, Path(__file__).stat().st_mtime)
    with SCENARIO_LOCK:
        if not disk.exists() or disk.stat().st_mtime < stamp:
            ONBELLEK.mkdir(exist_ok=True)
            disk.write_bytes(gzip.compress(json.dumps(build(), separators=(",", ":")).encode("utf-8"), 6))
        return disk.read_bytes()


def load_tanker_catalog():
    """53 günlük tarama yavaştır; sonucu saklanır, veri dosyaları değişmedikçe yeniden yapılmaz."""
    files = sorted(glob.glob(os.path.join(DATA_DIR, "**", "ais_*.json"), recursive=True))
    key = [[os.path.basename(f), os.path.getsize(f)] for f in files]
    disk = ONBELLEK / "katalog.json"
    try:
        saved = json.loads(disk.read_text(encoding="utf-8"))
        if saved["key"] == key:
            return saved["tankers"]
    except (OSError, ValueError, KeyError):
        pass
    tankers = scan_tanker_tracks(DATA_DIR)
    ONBELLEK.mkdir(exist_ok=True)
    disk.write_text(json.dumps({"key": key, "tankers": tankers}), encoding="utf-8")
    return tankers


ANOMALI_TURLERI = {"Konum sıçraması (kn)": "AIS_SPOOF_JUMP", "AIS boşluğu (sn)": "AIS_GAP", "Hız tutarsızlığı (kn)": "SPEED_MISMATCH"}


def build_anomaly_catalog():
    """53 günlük taramanın olaylarından (kod/veri_analizi.py) her gün için en çok bir örnek seçer.

    Olay ham kayıtlarda yeniden ölçülür. Olayın iki yanındaki kayıtlar denizde değilse örnek alınmaz.
    """
    csv = KOK / "sunum" / "tablolar" / "anomali_olaylari.csv"
    disk = ONBELLEK / "anomali_katalogu.json"
    if disk.exists() and (not csv.exists() or disk.stat().st_mtime > max(csv.stat().st_mtime, Path(__file__).stat().st_mtime)):
        return json.loads(disk.read_text(encoding="utf-8"))
    if not csv.exists():
        return []
    table, files, out = pd.read_csv(csv, encoding="utf-8-sig"), ais_files(), []
    chart = json.loads((KOK / "veri" / "statik_harita.geojson").read_text(encoding="utf-8"))
    land = shapely.union_all([shapely.geometry.shape(f["geometry"]) for f in chart["features"]
                              if f["properties"]["nesne"] == "LNDARE" and "Polygon" in f["geometry"]["type"]])
    shapely.prepare(land)
    order = list(ANOMALI_TURLERI)
    for n, day in enumerate(sorted(set(table["gun"]) & set(files))):
        ships = {v["track_id"]: v for v in json.loads(files[day].read_text(encoding="utf-8"))["vessels"]}
        events = table[table["gun"] == day]
        for kind in order[n % 3:] + order[:n % 3]:
            found = None
            for e in events[events["tur"] == kind].sort_values("deger", ascending=False).itertuples():
                v = ships.get(e.track_id)
                if v is None or (kind.startswith("AIS") and e.deger > 2400) or (kind.startswith("Konum") and e.deger > 400):
                    continue
                pos = sorted((p["ts"], p["lat"], p["lon"], p["sog"]) for p in v["positions"]
                             if p["lat"] is not None and p["lon"] is not None and p["sog"] is not None and abs(p["lat"]) <= 90 and p["sog"] < 102.2)
                k = next((i for i, p in enumerate(pos) if p[0] == e.ts), 0)
                near = [p for p in pos if pos[max(k - 1, 0)][0] - 480 <= p[0] <= e.ts + 480]
                if k < 4 or len(near) < 12 or shapely.contains_xy(land, [p[2] for p in near], [p[1] for p in near]).any():
                    continue
                a, b = pos[k - 1], pos[k]
                dt, metres = b[0] - a[0], _metre(a[1], a[2], b[1], b[2])
                knots = metres / max(dt, 1) / 0.514444
                if kind.startswith("AIS"):
                    if dt < 600 or metres < max(500, dt):      # ortalama 2 kn'den yavaşsa gemi bağlı olabilir
                        continue
                    title = f"{dt // 60} dk {dt % 60} sn sinyal yok, bu sürede {metres / 1000:.1f} km yol".replace(".", ",")
                elif kind.startswith("Konum"):
                    if knots < 38 or metres < 200:
                        continue
                    title = f"{dt} sn'de {metres:.0f} m sıçrama ({knots:.0f} kn)"
                else:
                    c = pos[k + 1] if k + 1 < len(pos) else b
                    # olay satırı iki ardışık aralığın ilkidir
                    if abs(knots - a[3]) < 10 or knots > 38 or dt > 180:
                        continue
                    title = f"Beyan edilen hız {a[3]:.1f} kn, katedilen yola göre {knots:.1f} kn".replace(".", ",")
                found = {"type": ANOMALI_TURLERI[kind], "title": title, "date": day, "track_id": int(e.track_id), "ship_type": v["ship_type"],
                         "length_m": v["length_m"], "beam_m": v["beam_m"], "lat": b[1], "lon": b[2], "ts": int(b[0]), "olay_bas": int(a[0]),
                         "start": int(a[0]) - 480, "end": int(b[0]) + 480, "severity": "KRİTİK" if kind.startswith("Konum") else "YÜKSEK"}
                break
            if found:
                out.append({"anomaly_id": f"ANOM-{len(out) + 1:02d}", **found})
                break
    ONBELLEK.mkdir(exist_ok=True)
    disk.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def _startup_background_tasks():
    global MODEL_BUNDLE, ANOMALY_CATALOG, REAL_TANKER_CATALOG, SCAN_DONE
    for sid in scenario_files():          # önce senaryolar: arayüz taramayı beklemez
        try:
            scenario_payload(sid)
        except Exception as exc:
            print(f"[UYARI] {sid} hazırlanamadı: {exc}")
    print(f"[OK] {len(SCENARIO_CACHE)} senaryo oynatmaya hazır.")
    if os.path.exists(MODEL_PATH):
        MODEL_BUNDLE = joblib.load(MODEL_PATH)
        print(f"[OK] Eğitilmiş model yüklendi: {MODEL_PATH}")
    elif os.path.exists(DATA_DIR):
        MODEL_BUNDLE = train_captain_model(DATA_DIR, MODEL_PATH)

    if os.path.exists(DATA_DIR):
        REAL_TANKER_CATALOG = load_tanker_catalog()
        ANOMALY_CATALOG = build_anomaly_catalog()
        print(f"[OK] {len(ANOMALY_CATALOG)} gerçek AIS anomalisi ve {len(REAL_TANKER_CATALOG)} tanker geçişi indekslendi.")
    SCAN_DONE = True
    for sid in ("acik_01", "acik_02", "acik_03"):      # şerit ihlali demosu düğmeye basınca beklemeden açılsın
        try:
            wrong_way_payload(sid)
        except Exception as exc:
            print(f"[UYARI] {sid} şerit ihlali demosu hazırlanamadı: {exc}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    Thread(target=_startup_background_tasks, daemon=True, name="bogaz-ai-startup").start()
    yield


app.router.lifespan_context = lifespan


# three.js ve yazı tipleri yerelden: arayüz internetsiz çalışır
app.mount("/yerel", StaticFiles(directory=KOK / "yerel"), name="yerel")


(KOK / "sunum" / "grafikler").mkdir(parents=True, exist_ok=True)
app.mount("/grafikler", StaticFiles(directory=KOK / "sunum" / "grafikler"), name="grafikler")


@app.get("/api/analiz")
def get_analysis():
    """kod/veri_analizi.py ve kod/model_karsilastirma.py çıktıları: grafik adları ve tablolar."""
    tables = {}
    for p in sorted((KOK / "sunum" / "tablolar").glob("*.csv")):
        if p.stat().st_size < 20000:                     # ham olay listesi ekrana dökülmez
            df = pd.read_csv(p, dtype=str, keep_default_na=False)
            tables[p.stem] = {"kolon": list(df.columns), "satir": df.values.tolist()}
    return {"grafikler": sorted(p.stem for p in (KOK / "sunum" / "grafikler").glob("*.png")), "tablolar": tables}


@app.get("/api/eksen")
def get_axis():
    return pd.read_csv(KOK / "veri" / "eksen.csv")[["lat", "lon"]].values.tolist()


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    if os.path.exists(HTML_PATH):
        return FileResponse(HTML_PATH, headers={"Cache-Control": "no-store"})      # tarayıcı eski sürümü açmasın
    return HTMLResponse("<h3>bogaz_ai_istanbul_3d_simulator_v6.html bulunamadı.</h3>")


@app.get("/api/status")
def get_status():
    return {
        "model_loaded": MODEL_BUNDLE is not None,
        "anomaly_count": len(ANOMALY_CATALOG),
        "tanker_catalog_count": len(REAL_TANKER_CATALOG),
        "scan_done": SCAN_DONE,
    }


@app.get("/api/harita")
def get_chart():
    return Response(map_payload("harita", _build_chart), media_type="application/json", headers={"Content-Encoding": "gzip"})


@app.get("/api/kiyi")
def get_coast_grid():
    return Response(map_payload("kiyi", _build_coast_grid), media_type="application/json",
                    headers={"Content-Encoding": "gzip"})


@app.get("/api/scenarios")
def list_scenarios():
    return {"scenarios": list(scenario_files())}


@app.get("/api/scenario/{sid}")
def get_scenario(sid: str):
    if sid not in scenario_files():
        raise HTTPException(status_code=404, detail=f"Senaryo yok: {sid}")
    try:
        body = scenario_payload(sid)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return Response(body, media_type="application/json", headers={"Content-Encoding": "gzip"})


@app.get("/api/demo/serit/{sid}")
def get_wrong_way(sid: str):
    if sid not in scenario_files():
        raise HTTPException(status_code=404, detail=f"Senaryo yok: {sid}")
    try:
        body = wrong_way_payload(sid)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return Response(body, media_type="application/json", headers={"Content-Encoding": "gzip"})


@app.get("/api/anomalies")
def get_anomalies():
    return {"anomalies": ANOMALY_CATALOG}


@app.get("/api/tankers")
def get_tankers():
    return {"tankers": REAL_TANKER_CATALOG}


def ais_files() -> Dict[str, Path]:
    return {p.stem[4:]: p for p in sorted((KOK / "ais_data").glob("**/ais_*.json"))}


def passage_table() -> pd.DataFrame:
    return pd.read_csv(KOK / "veri" / "gecis_katalogu.csv", dtype={"passage_id": str})


@app.get("/api/ais")
def get_ais_days():
    """ais_data/ içindeki günler ve her gündeki tanker geçişleri."""
    days = {day: {"gun": day, "mb": round(p.stat().st_size / 1e6), "gecisler": []} for day, p in ais_files().items()}
    for row in passage_table().sort_values("giris_ts").itertuples():
        if row.gun in days:
            days[row.gun]["gecisler"].append({
                "id": row.passage_id, "track": int(row.track_id), "giris_ts": int(row.giris_ts),
                "sure_dk": row.sure_dk, "boy": None if pd.isna(row.length_m) else row.length_m, "hiz": row.ort_hiz_kn,
            })
    return {"gunler": list(days.values())}


def ais_window(start: int, end: int, track_id: int):
    """Bir geminin start-end arasındaki geçerli kayıtları ve aynı süredeki öbür gemiler."""
    # gece yarısını aşan geçişler iki günün dosyasından okunur
    files = ais_files()
    days = sorted({pd.Timestamp(ts, unit="s").strftime("%Y-%m-%d") for ts in (start - 180, end)} & set(files))
    vessels: Dict[int, Dict[str, Any]] = {}
    for day in days:
        for v in json.loads(files[day].read_text(encoding="utf-8"))["vessels"]:
            rows = [(p["ts"], p["lat"], p["lon"], p["sog"], p["cog"]) for p in v["positions"]
                    if start - 180 <= p["ts"] <= end and p["lat"] is not None and p["lon"] is not None
                    and abs(p["lat"]) <= 90 and abs(p["lon"]) <= 180]
            if rows:
                item = vessels.setdefault(v["track_id"], {"id": v["track_id"], "tip": v["ship_type"], "boy": v["length_m"], "k": []})
                item["k"] += rows
    for item in vessels.values():
        item["k"] = [list(k) for k in sorted({k[0]: k for k in item["k"]}.values())]
    own = vessels.pop(track_id, {"k": []})
    track = [k for k in own["k"] if k[0] >= start and k[3] is not None and k[4] is not None and k[3] < 102.2 and k[4] < 360]
    return track, list(vessels.values())


@app.get("/api/anomali/{anomaly_id}")
def get_anomaly_window(anomaly_id: str):
    """Anomali örneği: olaydan 8 dk önce başlayıp 8 dk sonra biten ham iz ve çevresindeki trafik."""
    a = next((x for x in ANOMALY_CATALOG if x["anomaly_id"] == anomaly_id), None)
    if a is None:
        raise HTTPException(status_code=404, detail=f"Anomali yok: {anomaly_id}")
    track, traffic = ais_window(a["start"], a["end"], a["track_id"])
    body = {"id": anomaly_id, "baslik": f"AIS ANOMALİSİ · {a['date']} · Track {a['track_id']}", "gemi": {"length_m": a["length_m"], "beam_m": a["beam_m"], "draft_m": None},
            "iz": track, "gercek_iz": track, "trafik": traffic, "metrikler": {}, "olay": a}
    return Response(gzip.compress(json.dumps(body, separators=(",", ":")).encode("utf-8"), 4),
                    media_type="application/json", headers={"Content-Encoding": "gzip"})


@app.get("/api/ais/{passage_id}")
def get_ais_passage(passage_id: str):
    """Bir tanker geçişinin ham AIS izi ve çevresindeki trafik (arayüzdeki senaryo biçiminde)."""
    table = passage_table()
    table = table[table["passage_id"] == passage_id]
    if table.empty:
        raise HTTPException(status_code=404, detail=f"Geçiş yok: {passage_id}")
    row = table.iloc[0]
    start, end = int(row["giris_ts"]), int(row["cikis_ts"])
    track, traffic = ais_window(start, end, int(row["track_id"]))
    if len(track) < 2:
        raise HTTPException(status_code=404, detail=f"AIS dosyalarında bu geçişin izi yok: {passage_id}")
    vessel = {k: None if pd.isna(row[k]) else float(row[k]) for k in ("length_m", "beam_m", "draft_m")}
    body = {"id": passage_id, "baslik": f"GERÇEK AIS · {row['gun']} · Track {row['track_id']}", "gemi": vessel,
            "iz": track, "gercek_iz": track, "trafik": traffic, "metrikler": {}}
    return Response(gzip.compress(json.dumps(body, separators=(",", ":")).encode("utf-8"), 4),
                    media_type="application/json", headers={"Content-Encoding": "gzip"})


class ScenarioRequest(BaseModel):
    vessel: Dict[str, Any]
    surrounding_vessels: Optional[List[Dict[str, Any]]] = None


@app.post("/api/run_scenario")
def run_scenario(req: ScenarioRequest):
    positions = req.vessel.get("positions", [])
    if not positions:
        raise HTTPException(status_code=400, detail="Senaryo gemisinin positions dizisi eksik.")
    own_track_id = req.vessel.get("track_id")
    surrounding_vessels = [
        vessel for vessel in (req.surrounding_vessels or [])
        if own_track_id is None or vessel.get("track_id") != own_track_id
    ]
    specs = {
        "length_m": float(req.vessel.get("length_m") or 245.0),
        "beam_m": float(req.vessel.get("beam_m") or 42.0),
        "draft_m": float(req.vessel.get("draft_m") or 14.2),
        "a": float(req.vessel.get("a") or 198.0),
        "b": float(req.vessel.get("b") or 47.0),
        "c": float(req.vessel.get("c") or 21.0),
        "d": float(req.vessel.get("d") or 21.0),
    }
    with SIMULATION_LOCK:
        return simulate_ai_captain_rollout(positions, specs, surrounding_vessels)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
