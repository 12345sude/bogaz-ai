"""
BOĞAZ-AI v6.1 | Trafik Farkındalıklı Otonom Tanker Kaptanı Eğitim ve Çıkarım Hattı
----------------------------------------------------------------------------------
- Resmi bogaz.py (Eksen.s_e, ilerlet) ve harita_kontrol.py (HaritaKontrol) entegreli
- Çevredeki gemilerden dinamik trafik & CPA/TCPA özellikleri çıkarır
- Harita (lat/lon) ve Düzleştirilmiş Kanal (s-e) karşılaştırma grafiği üretir
"""

import glob
import json
import math
import os
import sys
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

for candidate_dir in [".", "./paket_v1_kalan", "./kod"]:
    if os.path.exists(os.path.join(candidate_dir, "bogaz.py")) and candidate_dir not in sys.path:
        sys.path.insert(0, candidate_dir)

from bogaz import Eksen, ilerlet
from harita_kontrol import HaritaKontrol

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAS_LGB = False


def resolve_asset_path(filename: str) -> str:
    for base in [os.path.dirname(os.path.abspath(__file__)), ".", "./paket_v1_kalan", "./ais_data", "./veri", "./senaryolar"]:
        path = os.path.join(base, filename)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Gerekli veri dosyası bulunamadı: {filename}")


EKSEN_PATH = resolve_asset_path("eksen.csv")
HARITA_DIR = os.path.dirname(os.path.abspath(resolve_asset_path("statik_harita.geojson")))

EKSEN = Eksen(EKSEN_PATH)
HARITA = HaritaKontrol(HARITA_DIR, sig_su_m=10.0)


def check_grounding(start_lat: float, start_lon: float, end_lat: float, end_lon: float) -> bool:
    """HaritaKontrol ile karaya/sığ suya oturma kontrolü."""
    res = HARITA.karaya_oturma_adimi(
        [float(start_lat), float(end_lat)],
        [float(start_lon), float(end_lon)],
    )
    if isinstance(res, dict):
        return bool(res.get("ihlal", False) or res.get("karaya_oturma", False) or res.get("sig_su", False))
    if isinstance(res, (tuple, list)):
        return bool(any(res))
    return bool(res)


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def angle_diff_deg(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def compute_official_channel_features(lats, lons):
    """Resmi bogaz.py Eksen.s_e() üzerinden s (km), e (m) ve yerel eksen yönü H'yi hesaplar."""
    lats_arr = np.asarray(lats, dtype=float)
    lons_arr = np.asarray(lons, dtype=float)
    S_raw, E_raw, H_raw = EKSEN.s_e(lats_arr, lons_arr)
    # S_raw metre ise km'ye çevir (Boğaz ~31 km; 100'den büyükse metredir)
    s_km = np.asarray(S_raw, dtype=float)
    if np.nanmax(s_km) > 100.0:
        s_km = s_km / 1000.0
    e_m = np.asarray(E_raw, dtype=float)
    ch_brg = np.asarray(H_raw, dtype=float) % 360.0
    return s_km, e_m, ch_brg


def compute_cpa_tcpa(own_lat, own_lon, own_sog, own_cog, tgt_lat, tgt_lon, tgt_sog, tgt_cog):
    """İki gemi arasındaki En Yakın Yaklaşma Mesafesi (CPA - m) ve Süresi (TCPA - sn)."""
    scale_x = 111320.0 * math.cos(math.radians(own_lat))
    rx = (tgt_lon - own_lon) * scale_x
    ry = (tgt_lat - own_lat) * 111320.0

    own_v = own_sog * 0.514444
    tgt_v = tgt_sog * 0.514444
    vx = tgt_v * math.sin(math.radians(tgt_cog)) - own_v * math.sin(math.radians(own_cog))
    vy = tgt_v * math.cos(math.radians(tgt_cog)) - own_v * math.cos(math.radians(own_cog))

    v2 = vx * vx + vy * vy
    if v2 < 1e-4:
        return math.hypot(rx, ry), 9999.0

    tcpa = -((rx * vx + ry * vy) / v2)
    tcpa_clamped = max(0.0, min(tcpa, 1800.0))
    cpa = math.hypot(rx + vx * tcpa_clamped, ry + vy * tcpa_clamped)
    return cpa, tcpa


def extract_traffic_features_at_step(
    own_lat, own_lon, own_sog, own_cog, own_s_km, own_e_m, neighbors_df
):
    """Çevredeki gemilerden en kritik trafik & CPA/TCPA özelliklerini çıkarır."""
    feats = {
        "oncoming_dist_m": 3000.0,
        "oncoming_de_m": 0.0,
        "oncoming_cpa_m": 3000.0,
        "oncoming_tcpa_s": 999.0,
        "sameway_dist_m": 3000.0,
        "sameway_de_m": 0.0,
        "sameway_dsog_kn": 0.0,
        "traffic_density_1500m": 0.0,
    }
    if neighbors_df is None or neighbors_df.empty:
        return feats

    dists = haversine_m(own_lat, own_lon, neighbors_df["lat"].values, neighbors_df["lon"].values)
    near_mask = dists < 3000.0
    if not np.any(near_mask):
        return feats

    sub = neighbors_df[near_mask].copy()
    sub["dist_m"] = dists[near_mask]
    feats["traffic_density_1500m"] = float((sub["dist_m"] < 1500.0).sum())

    cog_diff = np.abs(angle_diff_deg(sub["cog"].values, own_cog))

    # Karşı yönden gelen gemiler
    oncoming = sub[cog_diff > 100.0]
    if not oncoming.empty:
        closest_on = oncoming.loc[oncoming["dist_m"].idxmin()]
        _, tgt_e_arr, _ = EKSEN.s_e(np.array([float(closest_on["lat"])]), np.array([float(closest_on["lon"])]))
        tgt_e = float(tgt_e_arr[0])
        cpa, tcpa = compute_cpa_tcpa(
            own_lat, own_lon, own_sog, own_cog,
            float(closest_on["lat"]), float(closest_on["lon"]),
            float(closest_on["sog"]), float(closest_on["cog"]),
        )
        feats["oncoming_dist_m"] = float(closest_on["dist_m"])
        feats["oncoming_de_m"] = float(tgt_e - own_e_m)
        feats["oncoming_cpa_m"] = float(min(cpa, 3000.0))
        feats["oncoming_tcpa_s"] = float(np.clip(tcpa, -300.0, 999.0))

    # Aynı yönde giden gemiler
    sameway = sub[cog_diff <= 100.0]
    if not sameway.empty:
        closest_sw = sameway.loc[sameway["dist_m"].idxmin()]
        _, tgt_e_arr, _ = EKSEN.s_e(np.array([float(closest_sw["lat"])]), np.array([float(closest_sw["lon"])]))
        tgt_e = float(tgt_e_arr[0])
        feats["sameway_dist_m"] = float(closest_sw["dist_m"])
        feats["sameway_de_m"] = float(tgt_e - own_e_m)
        feats["sameway_dsog_kn"] = float(closest_sw["sog"] - own_sog)

    return feats


def _clean_ais_positions(positions):
    df = pd.DataFrame(positions)
    if df.empty:
        return df

    for col in ("ts", "lat", "lon", "sog", "cog", "heading", "rot_raw", "rot_deg_min"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["ts", "lat", "lon"]).sort_values("ts").drop_duplicates("ts")
    df = df[df["lat"].between(40.95, 41.26) & df["lon"].between(28.95, 29.20)].reset_index(drop=True)
    if df.empty:
        return df

    df["sog"] = df.get("sog", pd.Series(8.0, index=df.index)).fillna(8.0)
    df.loc[(df["sog"] >= 102.2) | (df["sog"] < 0), "sog"] = np.nan
    df["sog"] = df["sog"].interpolate(limit_direction="both").fillna(8.0)

    df["cog"] = df.get("cog", pd.Series(0.0, index=df.index)).fillna(0.0)
    df.loc[(df["cog"] >= 360.0) | (df["cog"] < 0), "cog"] = np.nan
    df["cog"] = df["cog"].ffill().bfill().fillna(0.0)

    df["heading"] = df.get("heading", df["cog"]).fillna(df["cog"])
    invalid_heading = (df["heading"] == 511) | (df["heading"] < 0) | (df["heading"] > 360)
    df.loc[invalid_heading, "heading"] = df.loc[invalid_heading, "cog"]

    rot = df["rot_deg_min"] if "rot_deg_min" in df.columns else pd.Series(0.0, index=df.index)
    if "rot_raw" in df.columns:
        rot = rot.where(df["rot_raw"] != -128, 0.0)
    df["rot_deg_min"] = rot.fillna(0.0)
    return df


def _find_companion_data_file(data_dir, filename):
    data_path = os.path.abspath(data_dir)
    roots = [data_path, os.path.dirname(data_path), os.getcwd()]
    candidates = []
    for root in roots:
        candidates.extend([
            os.path.join(root, "veri", filename),
            os.path.join(root, filename),
        ])
    for path in dict.fromkeys(candidates):
        if os.path.isfile(path):
            return path
    return None


def load_and_clean_ais_with_traffic(data_dir="./ais_data"):
    json_files = sorted(glob.glob(os.path.join(data_dir, "**", "ais_*.json"), recursive=True))
    if not json_files:
        raise FileNotFoundError(f"'{data_dir}' klasöründe ais_*.json dosyası bulunamadı.")

    passages_path = _find_companion_data_file(data_dir, "kesilmis_gecisler.csv")
    catalog_path = _find_companion_data_file(data_dir, "gecis_katalogu.csv")
    if bool(passages_path) != bool(catalog_path):
        raise FileNotFoundError(
            "Kalite süzgeçli geçişleri kullanmak için kesilmis_gecisler.csv "
            "ve gecis_katalogu.csv birlikte bulunmalıdır."
        )

    curated_tracks_by_day = {}
    curated_json_keys = set()
    if passages_path and catalog_path:
        catalog = pd.read_csv(catalog_path, low_memory=False)
        passages = pd.read_csv(
            passages_path,
            usecols=["ts", "lat", "lon", "sog", "cog", "heading", "rot_raw", "rot_deg_min",
                     "phase", "passage_id", "track_id"],
            low_memory=False,
        )
        catalog["passage_id"] = catalog["passage_id"].astype(str)
        passages["passage_id"] = passages["passage_id"].astype(str)
        csv_passage_ids = set(passages["passage_id"])
        matched_catalog = catalog[catalog["passage_id"].isin(csv_passage_ids)].copy()

        for row in matched_catalog.itertuples(index=False):
            curated_json_keys.add((str(row.gun), str(row.track_id)))

        eligible = matched_catalog["egitime_uygun"].astype(str).str.strip().str.lower().isin(
            {"true", "1", "yes"}
        )
        has_data_error = matched_catalog["veri_hatasi"].astype(str).str.strip().str.lower().isin(
            {"true", "1", "yes"}
        )
        ship_type = pd.to_numeric(matched_catalog["ship_type"], errors="coerce")
        eligible_ids = set(matched_catalog.loc[
            eligible & ~has_data_error & ship_type.between(80, 89), "passage_id"
        ])
        metadata = matched_catalog.set_index("passage_id").to_dict("index")
        passages = passages[
            passages["passage_id"].isin(eligible_ids) & passages["phase"].eq("gecis")
        ]

        for passage_id, group in passages.groupby("passage_id", sort=False):
            meta = metadata[passage_id]
            day_str = str(meta["gun"])
            track_id = str(meta["track_id"])
            vessel_meta = {
                "track_id": track_id,
                "ship_type": int(pd.to_numeric(meta["ship_type"], errors="coerce")),
                "length_m": meta.get("length_m"),
                "beam_m": meta.get("beam_m"),
                "draft_m": meta.get("draft_m"),
                "_training_source": "curated_csv",
            }
            curated_tracks_by_day.setdefault(day_str, []).append(
                (vessel_meta, _clean_ais_positions(group))
            )

    all_training_rows = []

    for fpath in json_files:
        with open(fpath, "r", encoding="utf-8") as f:
            payload = json.load(f)

        day_str = payload.get("date", os.path.basename(fpath))
        day_vessels = []
        tanker_candidates = []

        for v in payload.get("vessels", []):
            positions = v.get("positions", [])
            if len(positions) < 15:
                continue

            df_v = _clean_ais_positions(positions)
            if len(df_v) < 15:
                continue

            tid = str(v.get("track_id"))
            df_v["track_id"] = tid
            df_v["ts_bucket"] = (df_v["ts"] // 30) * 30
            day_vessels.append(df_v[["track_id", "ts", "ts_bucket", "lat", "lon", "sog", "cog"]])

            if (str(day_str), tid) in curated_json_keys:
                continue

            ship_type = int(v.get("ship_type") or 0)
            if (80 <= ship_type <= 89) and (df_v["lat"].iloc[-1] - df_v["lat"].iloc[0] > 0.12):
                tanker_candidates.append((v, df_v))

        tanker_candidates.extend(curated_tracks_by_day.get(str(day_str), []))

        if not tanker_candidates:
            continue

        all_traffic_df = pd.concat(day_vessels, ignore_index=True)
        traffic_by_bucket = {k: g for k, g in all_traffic_df.groupby("ts_bucket")}

        for v_meta, df_t in tanker_candidates:
            if "ts_bucket" not in df_t.columns:
                df_t["ts_bucket"] = (df_t["ts"] // 30) * 30
            dt = df_t["ts"].diff().fillna(10).clip(lower=1)
            step_m = haversine_m(
                df_t["lat"].shift(1).fillna(df_t["lat"]),
                df_t["lon"].shift(1).fillna(df_t["lon"]),
                df_t["lat"], df_t["lon"]
            )
            df_t = df_t[(step_m / dt) * 1.94384 < 26.0].reset_index(drop=True)
            if len(df_t) < 20:
                continue

            s_km, e_m, ch_brg = compute_official_channel_features(df_t["lat"].values, df_t["lon"].values)
            df_t["s_km"] = s_km
            df_t["e_m"] = e_m
            df_t["channel_bearing"] = ch_brg
            df_t["heading_err_to_channel"] = angle_diff_deg(df_t["heading"].values, ch_brg)
            df_t["crab_angle_deg"] = angle_diff_deg(df_t["cog"].values, df_t["heading"].values)
            df_t["length_m"] = float(v_meta.get("length_m") or 245.0)
            df_t["beam_m"] = float(v_meta.get("beam_m") or 42.0)
            df_t["draft_m"] = float(v_meta.get("draft_m") or 13.5)
            df_t["full_track_id"] = f"{day_str}_{v_meta.get('track_id')}"

            traffic_rows = []
            tid = str(v_meta.get("track_id"))
            for row in df_t.itertuples():
                bucket_df = traffic_by_bucket.get(row.ts_bucket)
                neighbors = bucket_df[bucket_df["track_id"] != tid] if bucket_df is not None else None
                traffic_rows.append(
                    extract_traffic_features_at_step(
                        row.lat, row.lon, row.sog, row.cog, row.s_km, row.e_m, neighbors
                    )
                )

            df_traf = pd.DataFrame(traffic_rows)
            df_merged = pd.concat([df_t.reset_index(drop=True), df_traf], axis=1)

            df_merged["dt_next"] = df_merged["ts"].shift(-1) - df_merged["ts"]
            df_merged["target_delta_cog"] = angle_diff_deg(df_merged["cog"].shift(-1), df_merged["cog"])
            df_merged["target_sog"] = df_merged["sog"].shift(-1)
            df_merged = df_merged.dropna(subset=["dt_next", "target_delta_cog", "target_sog"])
            df_merged = df_merged[(df_merged["dt_next"] > 0) & (df_merged["dt_next"] <= 120)]
            df_merged = df_merged[df_merged["target_delta_cog"].abs() <= 25.0]
            df_merged["training_source"] = v_meta.get("_training_source", "daily_json")
            all_training_rows.append(df_merged)

    if not all_training_rows:
        raise ValueError("Eğitim için geçerli tanker geçişi çıkarılamadı.")

    train_df = pd.concat(all_training_rows, ignore_index=True)
    source_tracks = train_df.groupby("training_source")["full_track_id"].nunique().to_dict()
    print(
        f"      -> Kaynaklar: {source_tracks}; katalog hatalı olarak işaretli CSV geçişleri kullanılmadı."
    )
    return train_df


FEATURE_COLS = [
    "lat", "lon", "sog", "heading", "cog", "rot_deg_min",
    "length_m", "beam_m", "draft_m",
    "s_km", "e_m", "channel_bearing",
    "heading_err_to_channel", "crab_angle_deg",
    "oncoming_dist_m", "oncoming_de_m", "oncoming_cpa_m", "oncoming_tcpa_s",
    "sameway_dist_m", "sameway_de_m", "sameway_dsog_kn", "traffic_density_1500m"
]


def train_captain_model(data_dir="./ais_data", model_out="bogaz_ai_captain.pkl"):
    print("[1/3] Günlük AIS, eşzamanlı trafik ve kalite süzgeçli tanker geçişleri işleniyor...")
    train_df = load_and_clean_ais_with_traffic(data_dir)
    print(f"      -> {train_df['full_track_id'].nunique()} tanker geçişi ({len(train_df)} adım) hazırlandı.")

    unique_tracks = train_df["full_track_id"].unique()
    split_idx = max(1, int(len(unique_tracks) * 0.85))
    train_tracks = set(unique_tracks[:split_idx])
    mask = train_df["full_track_id"].isin(train_tracks)

    X_train, X_val = train_df.loc[mask, FEATURE_COLS], train_df.loc[~mask, FEATURE_COLS]
    yc_train, yc_val = train_df.loc[mask, "target_delta_cog"], train_df.loc[~mask, "target_delta_cog"]
    ys_train, ys_val = train_df.loc[mask, "target_sog"], train_df.loc[~mask, "target_sog"]

    print("[2/3] Trafik farkındalıklı Yapay Kaptan eğitiliyor...")
    if HAS_LGB:
        model_cog = lgb.LGBMRegressor(
            n_estimators=450, learning_rate=0.03, num_leaves=31,
            subsample_for_bin=50000, random_state=42, verbose=-1
        )
        model_sog = lgb.LGBMRegressor(
            n_estimators=350, learning_rate=0.03, num_leaves=31, random_state=42, verbose=-1
        )
    else:
        model_cog = HistGradientBoostingRegressor(max_iter=350, learning_rate=0.04, random_state=42)
        model_sog = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.04, random_state=42)

    model_cog.fit(X_train, yc_train)
    model_sog.fit(X_train, ys_train)

    if len(X_val) > 0:
        print(f"      -> Val Rota MAE: {np.mean(np.abs(model_cog.predict(X_val) - yc_val)):.2f}° | "
              f"Hız MAE: {np.mean(np.abs(model_sog.predict(X_val) - ys_val)):.2f} kn")

    bundle = {
        "model_cog": model_cog,
        "model_sog": model_sog,
        "feature_cols": FEATURE_COLS
    }
    joblib.dump(bundle, model_out)
    print(f"[3/3] Model kaydedildi: {model_out}")
    return bundle


def predict_safe_action(bundle, state_dict, neighbors_df=None, dt_sec=10.0):
    """
    Trafik farkındalıklı ML tahmini + HaritaKontrol güvenlik kalkanı.
    NOT: bogaz.py ilerlet(lat, lon, cog, sog, dt) imza sırasını kullanır.
    """
    lat = float(state_dict["lat"])
    lon = float(state_dict["lon"])
    sog = float(state_dict["sog"])
    cog = float(state_dict["cog"])
    hdg = float(state_dict.get("heading", cog))

    s_km, e_m, ch_brg = compute_official_channel_features(np.array([lat]), np.array([lon]))
    traf = extract_traffic_features_at_step(
        lat, lon, sog, cog, float(s_km[0]), float(e_m[0]), neighbors_df
    )

    row_dict = {
        "lat": lat,
        "lon": lon,
        "sog": sog,
        "heading": hdg,
        "cog": cog,
        "rot_deg_min": float(state_dict.get("rot_deg_min", 0.0)),
        "length_m": float(state_dict.get("length_m", 245.0)),
        "beam_m": float(state_dict.get("beam_m", 42.0)),
        "draft_m": float(state_dict.get("draft_m", 13.5)),
        "s_km": float(s_km[0]),
        "e_m": float(e_m[0]),
        "channel_bearing": float(ch_brg[0]),
        "heading_err_to_channel": angle_diff_deg(hdg, float(ch_brg[0])),
        "crab_angle_deg": angle_diff_deg(cog, hdg),
        **traf
    }
    row = pd.DataFrame([row_dict])

    delta_cog = float(bundle["model_cog"].predict(row[bundle["feature_cols"]])[0])
    target_sog = float(np.clip(bundle["model_sog"].predict(row[bundle["feature_cols"]])[0], 5.0, 14.5))
    override_reason = "ML_TRAFFIC_CAPTAIN"

    # Karşıdan gelen gemi ile CPA < 250 m ve TCPA < 300 sn ise COLREG sancak kaçınması
    if traf["oncoming_cpa_m"] < 250.0 and 0 < traf["oncoming_tcpa_s"] < 300.0:
        delta_cog = max(delta_cog, +4.5)
        override_reason = "COLREG_CPA_EVASION"

    # Fiziksel dönüş sınırı (maks 2.5 deg/sn)
    max_turn = 2.5 * dt_sec
    delta_cog = float(np.clip(delta_cog, -max_turn, max_turn))
    cand_cog = (cog + delta_cog + 360.0) % 360.0

    # HaritaKontrol ile 60 saniyelik ileri projeksiyon kontrolü (illerlet(lat, lon, cog, sog, dt))
    test_lat, test_lon = ilerlet(lat, lon, cand_cog, target_sog, 60.0)
    if check_grounding(lat, lon, test_lat, test_lon):
        best_cog = float(ch_brg[0])
        for offset in [5, -5, 10, -10, 15, -15, 22, -22, 30, -30]:
            try_cog = (cand_cog + offset + 360.0) % 360.0
            t_lat, t_lon = ilerlet(lat, lon, try_cog, max(6.0, target_sog * 0.8), 60.0)
            if not check_grounding(lat, lon, t_lat, t_lon):
                best_cog = try_cog
                break
        cand_cog = best_cog
        delta_cog = angle_diff_deg(cand_cog, cog)
        override_reason = "HARITA_KONTROL_GROUNDING_GUARD"

    return {
        "recommended_cog": round(cand_cog, 2),
        "delta_cog": round(delta_cog, 2),
        "recommended_sog": round(target_sog, 2),
        "heuristic_override": override_reason,
        "s_km": round(float(s_km[0]), 3),
        "e_m": round(float(e_m[0]), 1),
        "oncoming_cpa_m": round(traf["oncoming_cpa_m"], 1)
    }


def plot_bosphorus_comparison(
    real_positions: list,
    ai_positions: list,
    out_png: str = "gecis_karsilastirma.png"
):
    """Organizatör formatında 2 panelli (Harita + s-e eğrisi) doğrulama grafiği."""
    eksen_df = pd.read_csv(EKSEN_PATH)
    lat_col = "lat" if "lat" in eksen_df.columns else eksen_df.columns[0]
    lon_col = "lon" if "lon" in eksen_df.columns else eksen_df.columns[1]

    r_lats = np.array([p["lat"] for p in real_positions])
    r_lons = np.array([p["lon"] for p in real_positions])
    r_s, r_e, _ = compute_official_channel_features(r_lats, r_lons)

    a_lats = np.array([p["lat"] for p in ai_positions])
    a_lons = np.array([p["lon"] for p in ai_positions])
    a_s, a_e, _ = compute_official_channel_features(a_lats, a_lons)

    t_lat, t_lon = float(real_positions[0]["lat"]), float(real_positions[0]["lon"])
    taban_lats, taban_lons = [t_lat], [t_lon]
    for i in range(len(real_positions) - 1):
        dt = max(1.0, float(real_positions[i + 1]["ts"] - real_positions[i]["ts"]))
        _, e_now, ch_b = compute_official_channel_features(np.array([t_lat]), np.array([t_lon]))
        corr = np.clip(-float(e_now[0]) * 0.15, -15.0, 15.0)
        t_lat, t_lon = ilerlet(t_lat, t_lon, (float(ch_b[0]) + corr) % 360.0, 10.0, dt)
        taban_lats.append(t_lat)
        taban_lons.append(t_lon)
    t_s, t_e, _ = compute_official_channel_features(np.array(taban_lats), np.array(taban_lons))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))

    ax1.plot(eksen_df[lon_col], eksen_df[lat_col], color="lightgray", linewidth=5, label="Eksen")
    ax1.plot(r_lons, r_lats, color="black", linewidth=1.8, label="Gerçek")
    ax1.plot(a_lons, a_lats, color="#4B2E83", linewidth=1.8, label="Boğaz-AI (Trafik)")
    ax1.plot(taban_lons, taban_lats, color="#2E7D32", linestyle="--", linewidth=1.4, label="Taban")
    ax1.set_xlim(28.985, 29.145)
    ax1.set_ylim(40.995, 41.230)
    ax1.grid(True, alpha=0.35)
    ax1.legend(loc="upper left")
    ax1.set_title("Harita Üzerinde İz")

    ax2.axhline(0, color="gray", linestyle=":", linewidth=1)
    ax2.plot(r_s, r_e, color="black", linewidth=1.8, label="Gerçek")
    ax2.plot(a_s, a_e, color="#4B2E83", linewidth=1.8, label="Boğaz-AI (Trafik)")
    ax2.plot(t_s, t_e, color="#2E7D32", linestyle="--", linewidth=1.4, label="Taban")
    ax2.set_xlabel("s (km)")
    ax2.set_ylabel("e (m)")
    ax2.grid(True, alpha=0.35)
    ax2.legend(loc="upper right")
    ax2.set_title("Düzleştirilmiş Kanal Ekseni (s - e)")

    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[GRAFİK] Karşılaştırma çıktısı kaydedildi: {out_png}")


if __name__ == "__main__":
    if os.path.exists("./ais_data"):
        train_captain_model("./ais_data", "bogaz_ai_captain.pkl")
