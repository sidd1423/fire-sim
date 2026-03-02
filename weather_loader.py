"""
weather_loader.py  —  Real current weather → fire simulation inputs

Primary source  : Open-Meteo  (https://open-meteo.com)
                  Free, no API key, global coverage, updates every 15 min.
                  Docs: https://open-meteo.com/en/docs
                  Endpoint: https://api.open-meteo.com/v1/forecast
                  Variables: temperature_2m, relative_humidity_2m,
                             precipitation, wind_speed_10m, wind_direction_10m

Fallback source : wttr.in  (https://wttr.in/:help)
                  Free, no API key, JSON weather service.
                  Endpoint: https://wttr.in/{lat},{lon}?format=j1

Static fallback : Moderate fire-weather defaults — sim always runs.

Derived outputs for FireSimulation:
  wind_vec        (dx, dy) unit vector (grid coords: x=East, y=North)
  wind_strength   normalised 0–1 (60 km/h → 1.0)
  moisture_offset scalar -0.15 to +0.20 (applied to biome moisture_range)
  fire_danger     LOW / MODERATE / HIGH / EXTREME

Dependencies: requests  (pip install requests)
"""

import math
import requests

HEADERS = {"User-Agent": "wildfire-sim/1.0 (educational)"}
TIMEOUT = 10


# ─────────────────────────────────────────────────────────────────────────────
# 1. PRIMARY: Open-Meteo
#    https://open-meteo.com/en/docs
# ─────────────────────────────────────────────────────────────────────────────

def _fetch_open_meteo(lat: float, lon: float) -> dict:
    """
    Current conditions from Open-Meteo /v1/forecast.
    API docs: https://open-meteo.com/en/docs#current

    current variables requested:
      temperature_2m         °C
      relative_humidity_2m   %
      precipitation          mm (last hour)
      wind_speed_10m         km/h
      wind_direction_10m     degrees (meteorological: 0=from N, 90=from E)
    """
    resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude":        round(lat, 4),
            "longitude":       round(lon, 4),
            "current":         "temperature_2m,relative_humidity_2m,"
                               "precipitation,wind_speed_10m,wind_direction_10m",
            "wind_speed_unit": "kmh",
            "timezone":        "auto",
            "forecast_days":   1,
        },
        headers=HEADERS,
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    if "error" in data:
        raise ValueError(f"Open-Meteo: {data.get('reason', data)}")

    cur = data["current"]
    return {
        "temp_c":    float(cur.get("temperature_2m",       15.0)),
        "rh_pct":    float(cur.get("relative_humidity_2m", 50.0)),
        "wind_kmh":  float(cur.get("wind_speed_10m",        0.0)),
        "wind_deg":  float(cur.get("wind_direction_10m",    0.0)),
        "precip_mm": float(cur.get("precipitation",         0.0)),
        "source":    "Open-Meteo (https://open-meteo.com/en/docs)",
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. FALLBACK: wttr.in
#    https://wttr.in/:help
# ─────────────────────────────────────────────────────────────────────────────

def _fetch_wttr(lat: float, lon: float) -> dict:
    """
    Current conditions from wttr.in JSON API.
    API docs: https://wttr.in/:help
    Endpoint: https://wttr.in/{lat},{lon}?format=j1

    Fields from current_condition[0]:
      temp_C          °C
      humidity        %
      precipMM        mm
      windspeedKmph   km/h
      winddirDegree   degrees (meteorological)
    """
    resp = requests.get(
        f"https://wttr.in/{lat:.4f},{lon:.4f}",
        params={"format": "j1"},
        headers=HEADERS,
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    cc = resp.json()["current_condition"][0]
    return {
        "temp_c":    float(cc.get("temp_C",          15.0)),
        "rh_pct":    float(cc.get("humidity",         50.0)),
        "wind_kmh":  float(cc.get("windspeedKmph",     0.0)),
        "wind_deg":  float(cc.get("winddirDegree",     0.0)),
        "precip_mm": float(cc.get("precipMM",          0.0)),
        "source":    "wttr.in fallback (https://wttr.in/:help)",
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. STATIC FALLBACK
# ─────────────────────────────────────────────────────────────────────────────

_STATIC = {
    "temp_c":    20.0,
    "rh_pct":    40.0,
    "wind_kmh":  15.0,
    "wind_deg":  225.0,   # SW — common fire-promoting direction in Canada
    "precip_mm":  0.0,
    "source":    "static defaults (all weather APIs failed)",
}


# ─────────────────────────────────────────────────────────────────────────────
# 4. DERIVE FIRE INPUTS FROM RAW WEATHER
# ─────────────────────────────────────────────────────────────────────────────

def _derive(raw: dict) -> dict:
    """
    Convert raw weather → FireSimulation parameters.

    Wind vector
    -----------
    Meteorological wind direction = direction wind comes FROM.
    Spread direction = wind_deg + 180° (where fire goes).
    Grid coords: x=East (+dx), y=North (+dy).
      dx =  sin(spread_rad)
      dy =  cos(spread_rad)

    Wind strength
    -------------
    Linear 0–1, capped at 60 km/h.
    60 km/h is the approximate threshold for extreme fire behaviour in the
    FBP system (Forestry Canada FCFDG 1992, ST-X-3).

    Moisture offset
    ---------------
    Derived from RH and precipitation, added to biome moisture_range.
    Approximates how current fine fuel moisture deviates from the biome norm:
      RH component : centred at 50% RH
        RH=20% → -0.15,  RH=50% → 0,  RH=80% → +0.15
      Precip component : 1 mm/h → +0.05 (capped at +0.15)
    Conceptually mirrors FFMC fuel moisture sensitivity
    (Van Wagner 1987, FWI Technical Report 35).

    Fire danger
    -----------
    Simplified version of CWFIS Fire Danger Rating scale.
    Reference: https://cwfis.cfs.nrcan.gc.ca/background/summary/fdr
    """
    temp_c    = raw["temp_c"]
    rh_pct    = raw["rh_pct"]
    wind_kmh  = raw["wind_kmh"]
    wind_deg  = raw["wind_deg"]
    precip_mm = raw["precip_mm"]

    # Wind vector
    spread_deg = (wind_deg + 180.0) % 360.0
    rad = math.radians(spread_deg)
    dx, dy = math.sin(rad), math.cos(rad)
    mag = math.hypot(dx, dy)
    if mag > 0:
        dx /= mag; dy /= mag

    # Wind strength 0–1
    wind_strength = min(wind_kmh / 60.0, 1.0)

    # Moisture offset
    rh_offset     = (rh_pct - 50.0) / 50.0 * 0.15
    precip_offset = min(precip_mm * 0.05, 0.15)
    moisture_offset = round(max(-0.15, min(rh_offset + precip_offset, 0.20)), 3)

    # Fire danger rating
    if wind_kmh > 40 and rh_pct < 25 and precip_mm == 0:
        danger = "EXTREME"
    elif wind_kmh > 25 and rh_pct < 35 and precip_mm == 0:
        danger = "HIGH"
    elif rh_pct >= 70 or precip_mm >= 2:
        danger = "LOW"
    else:
        danger = "MODERATE"

    summary = (
        f"  Source  : {raw['source']}\n"
        f"  Temp    : {temp_c:.1f}°C   RH: {rh_pct:.0f}%   "
        f"Precip: {precip_mm:.1f} mm/h\n"
        f"  Wind    : {wind_kmh:.1f} km/h from {wind_deg:.0f}° "
        f"→ spread direction {spread_deg:.0f}°\n"
        f"  Danger  : {danger}\n"
        f"  Inputs  : wind_vec=({dx:.2f},{dy:.2f})  "
        f"wind_strength={wind_strength:.2f}  "
        f"moisture_offset={moisture_offset:+.3f}"
    )

    return {
        "wind_vec":        (round(dx, 4), round(dy, 4)),
        "wind_strength":   round(wind_strength, 3),
        "moisture_offset": moisture_offset,
        "wind_kmh":        wind_kmh,
        "wind_deg":        wind_deg,
        "spread_deg":      spread_deg,
        "temp_c":          temp_c,
        "rh_pct":          rh_pct,
        "precip_mm":       precip_mm,
        "fire_danger":     danger,
        "source":          raw["source"],
        "summary":         summary,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. PUBLIC ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def get_fire_weather(lat: float, lon: float) -> dict:
    """
    Fetch current weather for (lat, lon) and return FireSimulation-ready inputs.

    Tries Open-Meteo → wttr.in → static defaults.

    Returns:
        wind_vec        (dx, dy)   unit vector — use as wind=
        wind_strength   float      0–1         — use as wind_strength=
        moisture_offset float                  — pass to apply_weather_to_profile()
        wind_kmh / wind_deg / spread_deg       raw wind values
        temp_c / rh_pct / precip_mm            raw met observations
        fire_danger     str        LOW/MODERATE/HIGH/EXTREME
        source          str        which API provided the data
        summary         str        human-readable block for printing
    """
    for fetcher, name in [
        (_fetch_open_meteo, "Open-Meteo"),
        (_fetch_wttr,       "wttr.in"),
    ]:
        try:
            raw = fetcher(lat, lon)
            print(f"  Weather fetched from {name}")
            return _derive(raw)
        except Exception as exc:
            print(f"  {name} failed ({exc}), trying fallback …")

    print("  All weather APIs failed — using static defaults")
    return _derive(_STATIC)


# ─────────────────────────────────────────────────────────────────────────────
# 6. HELPER: adjust biome moisture_range with current weather
# ─────────────────────────────────────────────────────────────────────────────

def apply_weather_to_profile(profile: dict, weather: dict) -> dict:
    """
    Return a copy of biome profile with moisture_range shifted by
    weather["moisture_offset"].

    Keeps the biome's relative fuel character while reflecting today's
    actual humidity and precipitation.

    Example:
        from fire_simulation import BIOME_PROFILES
        profile = BIOME_PROFILES["boreal_spruce"]
        w = get_fire_weather(56.73, -111.38)
        adjusted = apply_weather_to_profile(profile, w)
        sim = FireSimulation(..., moisture_range=adjusted["moisture_range"])
    """
    mo = weather["moisture_offset"]
    lo, hi = profile["moisture_range"]
    new_lo = round(max(0.02, lo + mo), 3)
    new_hi = round(min(0.95, hi + mo), 3)
    if new_lo >= new_hi:
        new_hi = round(new_lo + 0.05, 3)

    out = dict(profile)
    out["moisture_range"] = (new_lo, new_hi)
    out["_weather_adjusted"] = True
    return out
