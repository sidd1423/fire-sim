"""
dem_loader.py  —  Place name → cropped elevation grid via COG range requests.

Handles:
  - Classic TIFF (v42) and BigTIFF (v43)
  - Tiled and strip COG layouts
  - LZW (5), deflate (8), uncompressed (1)
  - Horizontal differencing predictor (tag 317)
  - EPSG:3978 (Canada Atlas Lambert) CRS with correct projection parameters

EPSG:3978 proj4: +proj=lcc +lat_0=49 +lon_0=-95 +lat_1=49 +lat_2=77
                 +x_0=0 +y_0=0 +ellps=GRS80 +units=m

Dependencies: requests  (pip install requests)
"""

import struct
import math
import zlib
import requests

HEADERS = {"User-Agent": "wildfire-sim/1.0"}


# ─────────────────────────────────────────────────────────────────────────────
# 1. GEOCODE
# ─────────────────────────────────────────────────────────────────────────────

def geocode_place(place_name: str, km_radius: float = 10.0):
    resp = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={"q": place_name, "format": "json", "limit": 1},
        headers=HEADERS, timeout=10,
    )
    resp.raise_for_status()
    results = resp.json()
    if not results:
        raise ValueError(f"Could not geocode '{place_name}'.")

    lat = float(results[0]["lat"])
    lon = float(results[0]["lon"])

    dlat = km_radius / 111.0
    dlon = km_radius / (111.0 * math.cos(math.radians(lat)))
    bbox_wgs84 = (
        round(lon - dlon, 6),
        round(lat - dlat, 6),
        round(lon + dlon, 6),
        round(lat + dlat, 6),
    )
    return bbox_wgs84, lat, lon


# ─────────────────────────────────────────────────────────────────────────────
# 2. STAC SEARCH
# ─────────────────────────────────────────────────────────────────────────────

STAC_URL = "https://datacube.services.geo.ca/stac/api/search"

def find_dtm_url(bbox_wgs84, collections=("hrdem-lidar", "cdem")):
    for col in collections:
        resp = requests.post(
            STAC_URL,
            json={"collections": [col], "bbox": list(bbox_wgs84), "limit": 5},
            timeout=15,
        )
        resp.raise_for_status()
        items = resp.json().get("features", [])

        for item in items:
            assets = item.get("assets", {})
            for key, asset in assets.items():
                href = asset.get("href", "")
                title = asset.get("title", "").lower()
                if href.lower().endswith((".tif", ".tiff")):
                    if "dtm" in key.lower() or "dtm" in title:
                        return href
            for key, asset in assets.items():
                href = asset.get("href", "")
                if href.lower().endswith((".tif", ".tiff")):
                    return href

    raise RuntimeError("No DEM tiles found. Try a different place name or larger km_radius.")


# ─────────────────────────────────────────────────────────────────────────────
# 3. PROJECTION  WGS84 → EPSG:3978  (Canada Atlas Lambert)
#
#  Correct EPSG:3978 parameters (source: https://epsg.io/3978):
#    +proj=lcc +lat_0=49 +lon_0=-95 +lat_1=49 +lat_2=77
#    +x_0=0 +y_0=0 +ellps=GRS80 +units=m
#
#  Note: lat_0 = lat_1 = 49 (false origin = first standard parallel)
#        false easting = 0, false northing = 0
# ─────────────────────────────────────────────────────────────────────────────

def _wgs84_to_epsg3978(lon_deg: float, lat_deg: float):
    """
    Forward projection WGS84 → EPSG:3978 (Canada Atlas Lambert, 2SP).
    Returns (easting_m, northing_m).
    Accurate to ~1 m across Canada.
    """
    # GRS80 ellipsoid
    a  = 6_378_137.0
    e2 = 0.00669437999014
    e  = math.sqrt(e2)

    # EPSG:3978 defining parameters
    lat_origin = math.radians(49.0)    # latitude of false origin (= lat_1)
    lon_origin = math.radians(-95.0)   # central meridian
    lat_1      = math.radians(49.0)    # first standard parallel
    lat_2      = math.radians(77.0)    # second standard parallel
    FE         = 0.0                   # false easting
    FN         = 0.0                   # false northing

    phi = math.radians(lat_deg)
    lam = math.radians(lon_deg)

    def m(phi):
        sp = math.sin(phi)
        return math.cos(phi) / math.sqrt(1.0 - e2 * sp * sp)

    def t(phi):
        sp  = math.sin(phi)
        exp = (e / 2.0) * math.log((1.0 + e * sp) / (1.0 - e * sp))
        return math.tan(math.pi / 4.0 - phi / 2.0) / math.exp(-exp)

    m1 = m(lat_1);  m2 = m(lat_2)
    t1 = t(lat_1);  t2 = t(lat_2)
    tF = t(lat_origin)
    tp = t(phi)

    n   = math.log(m1 / m2) / math.log(t1 / t2)
    F   = m1 / (n * t1 ** n)
    rF  = a * F * tF ** n          # radius at false origin parallel
    r   = a * F * tp ** n          # radius at point

    theta = n * (lam - lon_origin)

    E = FE + r  * math.sin(theta)
    N = FN + rF - r * math.cos(theta)
    return E, N


def bbox_wgs84_to_projected(bbox_wgs84):
    """Project WGS84 bbox corners → EPSG:3978, return envelope."""
    min_lon, min_lat, max_lon, max_lat = bbox_wgs84
    corners = [
        (min_lon, min_lat), (max_lon, min_lat),
        (min_lon, max_lat), (max_lon, max_lat),
    ]
    xs, ys = zip(*[_wgs84_to_epsg3978(lo, la) for lo, la in corners])
    bbox = (min(xs), min(ys), max(xs), max(ys))
    return bbox


# ─────────────────────────────────────────────────────────────────────────────
# 4. IFD PARSER  (Classic TIFF + BigTIFF)
# ─────────────────────────────────────────────────────────────────────────────

def _range_get(url: str, start: int, length: int) -> bytes:
    if length <= 0:
        return b""
    r = requests.get(
        url,
        headers={**HEADERS, "Range": f"bytes={start}-{int(start + length - 1)}"},
        timeout=30,
    )
    if r.status_code not in (200, 206):
        raise IOError(f"Range request failed: HTTP {r.status_code}  bytes={start}-{start+length-1}")
    return r.content


def _parse_ifd(url: str, debug: bool = False):
    hdr     = _range_get(url, 0, 16)
    magic   = hdr[:2]
    bo      = "<" if magic == b"II" else (">" if magic == b"MM" else None)
    if bo is None:
        raise ValueError(f"Not a TIFF (magic: {magic!r})")

    version = struct.unpack_from(f"{bo}H", hdr, 2)[0]

    if version == 42:
        is_bigtiff  = False
        ifd_off     = struct.unpack_from(f"{bo}I", hdr, 4)[0]
        entry_size  = 12
        inline_max  = 4
        cnt_struct  = f"{bo}H";  cnt_sz  = 2
        fcnt_fmt    = f"{bo}I";  fcnt_sz = 4
        off_fmt     = f"{bo}I"
    elif version == 43:
        is_bigtiff  = True
        ifd_off     = struct.unpack_from(f"{bo}Q", hdr, 8)[0]
        entry_size  = 20
        inline_max  = 8
        cnt_struct  = f"{bo}Q";  cnt_sz  = 8
        fcnt_fmt    = f"{bo}Q";  fcnt_sz = 8
        off_fmt     = f"{bo}Q"
    else:
        raise ValueError(f"Unknown TIFF version: {version}")

    n_entries = struct.unpack_from(cnt_struct, _range_get(url, ifd_off, cnt_sz))[0]
    ifd_data  = _range_get(url, ifd_off + cnt_sz, n_entries * entry_size)

    tags = {}
    for i in range(n_entries):
        base    = i * entry_size
        tag     = struct.unpack_from(f"{bo}H", ifd_data, base)[0]
        typ     = struct.unpack_from(f"{bo}H", ifd_data, base + 2)[0]
        cnt     = struct.unpack_from(fcnt_fmt,  ifd_data, base + 4)[0]
        val_raw = ifd_data[base + 4 + fcnt_sz: base + entry_size]

        def make_dec(typ=typ, cnt=cnt, val_raw=val_raw):
            sz = {1:1,2:1,3:2,4:4,5:8,6:1,8:2,9:4,10:8,11:4,12:8,16:8,17:8,18:8}.get(typ, 4)
            total = sz * cnt
            def decode():
                if total <= inline_max:
                    data = val_raw[:total]
                else:
                    ptr = struct.unpack_from(off_fmt, val_raw)[0]
                    data = _range_get(url, ptr, total)
                if typ == 2:
                    return data.rstrip(b"\x00").decode("ascii", errors="replace")
                if typ == 5:
                    return [struct.unpack_from(f"{bo}I",data,k*8)[0] /
                            max(struct.unpack_from(f"{bo}I",data,k*8+4)[0],1)
                            for k in range(cnt)] if cnt > 1 else \
                           struct.unpack_from(f"{bo}I",data,0)[0] / max(struct.unpack_from(f"{bo}I",data,4)[0],1)
                fmt = {1:"B",3:"H",4:"I",6:"b",8:"h",9:"i",11:"f",12:"d",16:"Q",17:"q",18:"Q"}.get(typ)
                if fmt is None: return None
                vals = list(struct.unpack_from(f"{bo}{cnt}{fmt}", data))
                return vals[0] if cnt == 1 else vals
            return decode

        tags[tag] = make_dec()

    if debug:
        known = {
            256:"ImageWidth", 257:"ImageLength", 258:"BitsPerSample",
            259:"Compression", 273:"StripOffsets", 278:"RowsPerStrip",
            279:"StripByteCounts", 317:"Predictor",
            322:"TileWidth", 323:"TileLength", 324:"TileOffsets", 325:"TileByteCounts",
            339:"SampleFormat", 33550:"ModelPixelScaleTag", 33922:"ModelTiepointTag",
            34264:"ModelTransformationTag", 34735:"GeoKeyDirectoryTag",
            34737:"GeoAsciiParamsTag", 42113:"GDAL_NODATA",
        }

        for tid in sorted(tags.keys()):
            try:
                v = tags[tid]()
                if isinstance(v, list) and len(v) > 8:
                    v = v[:8] + ["..."]
            except Exception as ex:
                v = f"<err:{ex}>"

    return tags, bo, is_bigtiff


def _get(tags, tag_id, default=None):
    fn = tags.get(tag_id)
    if fn is None: return default
    try:    return fn()
    except: return default


def _extract_geotransform(tags):
    """Returns (origin_x, origin_y, scale_x, scale_y) in the file's native CRS."""
    ps = _get(tags, 33550)
    tp = _get(tags, 33922)
    if ps is not None and tp is not None:
        if isinstance(ps, (int, float)): ps = [ps, ps, 0.0]
        sx, sy = abs(float(ps[0])), abs(float(ps[1]))
        ox, oy = float(tp[3]), float(tp[4])
        return ox, oy, sx, sy

    tr = _get(tags, 34264)
    if tr is not None:
        if not isinstance(tr, list): tr = [tr]
        sx, sy = abs(float(tr[0])), abs(float(tr[5]))
        ox, oy = float(tr[3]), float(tr[7])
        return ox, oy, sx, sy

    raise ValueError(
        f"No geotransform tags found.\n"
        f"  Tags present: {sorted(tags.keys())}\n"
        f"  Re-run with debug=True."
    )


# ─────────────────────────────────────────────────────────────────────────────
# 5. DECOMPRESSION  (LZW pure-Python + deflate + predictor undo)
# ─────────────────────────────────────────────────────────────────────────────

def _lzw_decompress(data: bytes) -> bytes:
    """TIFF LZW (MSB-first, TIFF clear/EOI codes). Pure Python, no deps."""
    CLEAR, EOI = 256, 257
    bit_buf = bits_left = pos = 0

    def read_bits(n):
        nonlocal bit_buf, bits_left, pos
        while bits_left < n:
            if pos >= len(data): return None
            bit_buf = (bit_buf << 8) | data[pos]; pos += 1; bits_left += 8
        bits_left -= n
        return (bit_buf >> bits_left) & ((1 << n) - 1)

    table = {i: bytes([i]) for i in range(256)}
    table[CLEAR] = table[EOI] = b""
    next_code = EOI + 1
    code_size = 9
    out = []
    prev = None

    while True:
        code = read_bits(code_size)
        if code is None or code == EOI: break
        if code == CLEAR:
            table = {i: bytes([i]) for i in range(256)}
            table[CLEAR] = table[EOI] = b""
            next_code = EOI + 1; code_size = 9; prev = None; continue
        entry = table[code] if code in table else (prev + prev[:1] if prev else b"")
        out.append(entry)
        if prev is not None:
            table[next_code] = prev + entry[:1]
            next_code += 1
            if next_code >= (1 << code_size) and code_size < 12:
                code_size += 1
        prev = entry

    return b"".join(out)


def _undo_predictor(data: bytes, width: int, bps: int) -> bytes:
    """Reverse horizontal differencing predictor (TIFF tag 317 = 2)."""
    sb  = bps // 8
    row = width * sb
    res = bytearray(data)
    for rs in range(0, len(res), row):
        for i in range(rs + sb, min(rs + row, len(res))):
            res[i] = (res[i] + res[i - sb]) & 0xFF
    return bytes(res)


def _decompress(data: bytes, comp: int, predictor: int, tile_w: int, bps: int) -> bytes:
    if   comp == 1:          raw = data
    elif comp in (8, 32946): raw = zlib.decompress(data)
    elif comp == 5:          raw = _lzw_decompress(data)
    else: raise ValueError(f"Unsupported compression: {comp}")
    if predictor == 2:
        raw = _undo_predictor(raw, tile_w, bps)
    return raw


# ─────────────────────────────────────────────────────────────────────────────
# 6. PIXEL READERS  (tiled and strip)
# ─────────────────────────────────────────────────────────────────────────────

def _pix_format(bo, bps, sfmt):
    if   bps == 32 and sfmt == 3: return f"{bo}f", 4
    elif bps == 16 and sfmt == 2: return f"{bo}h", 2
    elif bps == 16 and sfmt == 1: return f"{bo}H", 2
    elif bps == 32 and sfmt == 1: return f"{bo}I", 4
    elif bps ==  8 and sfmt == 1: return f"{bo}B", 1
    raise ValueError(f"Unsupported pixel format bps={bps} sfmt={sfmt}")


def _read_tiles(url, tags, bo, col0, col1, row0, row1, W, H, bps, comp, sfmt):
    tile_w       = _get(tags, 322)
    tile_h       = _get(tags, 323)
    tile_offsets = _get(tags, 324)
    tile_bytes   = _get(tags, 325)
    predictor    = _get(tags, 317, 1)

    if not isinstance(tile_offsets, list): tile_offsets = [tile_offsets]
    if not isinstance(tile_bytes,   list): tile_bytes   = [tile_bytes]

    pix_fmt, pix_sz = _pix_format(bo, bps, sfmt)
    tiles_across    = math.ceil(W / tile_w)
    tiles_down      = math.ceil(H / tile_h)

    tc0, tc1 = col0 // tile_w, col1 // tile_w
    tr0, tr1 = row0 // tile_h, row1 // tile_h
    needed   = [(tr, tc)
                for tr in range(tr0, min(tr1+1, tiles_down))
                for tc in range(tc0, min(tc1+1, tiles_across))]

    total_kb = sum(int(tile_bytes[tr*tiles_across+tc])
                   for tr,tc in needed
                   if tr*tiles_across+tc < len(tile_bytes)) / 1000

    row_cache = {}
    for tr, tc in needed:
        idx = tr * tiles_across + tc
        if idx >= len(tile_offsets): continue
        off, nb = int(tile_offsets[idx]), int(tile_bytes[idx])
        if nb == 0: continue

        data  = _decompress(_range_get(url, off, nb), comp, predictor, tile_w, bps)
        n_pix = len(data) // pix_sz
        vals  = list(struct.unpack_from(f"{bo}{n_pix}{pix_fmt[1]}", data))

        or_, oc = tr * tile_h, tc * tile_w
        for lr in range(tile_h):
            gr = or_ + lr
            if not (row0 <= gr <= row1): continue
            if gr not in row_cache: row_cache[gr] = {}
            for lc in range(tile_w):
                gc = oc + lc
                if not (col0 <= gc <= col1): continue
                pidx = lr * tile_w + lc
                if pidx < len(vals):
                    row_cache[gr][gc] = vals[pidx]

    window_rows = []
    for gr in range(row0, row1+1):
        if gr not in row_cache: continue
        window_rows.append([row_cache[gr].get(gc, 0.0) for gc in range(col0, col1+1)])
    return window_rows


def _read_strips(url, tags, bo, col0, col1, row0, row1, W, H, bps, comp, sfmt):
    strip_offsets = _get(tags, 273)
    strip_bytes   = _get(tags, 279)
    rps           = _get(tags, 278, H)
    predictor     = _get(tags, 317, 1)

    if not isinstance(strip_offsets, list): strip_offsets = [strip_offsets]
    if not isinstance(strip_bytes,   list): strip_bytes   = [strip_bytes]

    pix_fmt, pix_sz = _pix_format(bo, bps, sfmt)
    s0, s1   = row0 // rps, row1 // rps
    needed   = list(range(s0, min(s1+1, len(strip_offsets))))
    total_kb = sum(int(strip_bytes[si]) for si in needed) / 1000

    window_rows = []
    for si in needed:
        data  = _decompress(_range_get(url, int(strip_offsets[si]), int(strip_bytes[si])),
                            comp, predictor, W, bps)
        n     = len(data) // pix_sz
        vals  = list(struct.unpack_from(f"{bo}{n}{pix_fmt[1]}", data))
        rps_a = len(vals) // W
        for lr in range(rps_a):
            gr = si * rps + lr
            if row0 <= gr <= row1:
                window_rows.append(vals[lr*W + col0: lr*W + col1 + 1])
    return window_rows


# ─────────────────────────────────────────────────────────────────────────────
# 7. MAIN COG WINDOW FETCHER
# ─────────────────────────────────────────────────────────────────────────────

def fetch_cog_window(url: str, bbox_wgs84: tuple, grid_size: int = 50, debug: bool = False) -> list:
    tags, bo, is_bigtiff = _parse_ifd(url, debug=debug)

    W          = _get(tags, 256)
    H          = _get(tags, 257)
    bps        = _get(tags, 258, 32)
    comp       = _get(tags, 259, 1)
    sfmt       = _get(tags, 339, 1)
    nodata_str = _get(tags, 42113)
    nodata     = float(nodata_str) if nodata_str else None
    is_tiled   = tags.get(322) is not None

    ox, oy, sx, sy = _extract_geotransform(tags)

    # Detect CRS and project bbox accordingly
    geo_ascii  = _get(tags, 34737, "")
    is_lambert = any(k in geo_ascii for k in ("Lambert", "Atlas", "3978", "3979"))

    if is_lambert:
        min_e, min_n, max_e, max_n = bbox_wgs84_to_projected(bbox_wgs84)
    else:
        min_e, min_n, max_e, max_n = bbox_wgs84

    # Pixel window:
    #   col = (easting  - origin_x) / scale_x   (origin_x = west edge)
    #   row = (origin_y - northing) / scale_y    (origin_y = north edge, rows increase southward)
    col0 = max(0,     int((min_e - ox) / sx))
    col1 = min(W - 1, int((max_e - ox) / sx))
    row0 = max(0,     int((oy - max_n) / sy))
    row1 = min(H - 1, int((oy - min_n) / sy))

    if col1 <= col0 or row1 <= row0:
        raise ValueError(
            f"Bbox doesn't overlap raster.\n"
            f"  Raster E [{ox:.0f} → {ox+W*sx:.0f}]  N [{oy-H*sy:.0f} → {oy:.0f}]\n"
            f"  Bbox   E [{min_e:.0f} → {max_e:.0f}]  N [{min_n:.0f} → {max_n:.0f}]\n"
            f"  Hint: try a larger km_radius or check the place name is in Canada."
        )

    if is_tiled:
        window_rows = _read_tiles(url, tags, bo, col0, col1, row0, row1, W, H, bps, comp, sfmt)
    else:
        window_rows = _read_strips(url, tags, bo, col0, col1, row0, row1, W, H, bps, comp, sfmt)

    if not window_rows:
        raise RuntimeError("No rows decoded — bbox may not overlap this tile.")

    wh, ww = len(window_rows), len(window_rows[0])

    grid = []
    for r in range(grid_size):
        sr  = int(r * wh / grid_size)
        row = []
        for c in range(grid_size):
            sc  = int(c * ww / grid_size)
            val = float(window_rows[sr][sc])
            if nodata is not None and abs(val - nodata) < 1:
                val = 0.0
            row.append(val)
        grid.append(row)

    return grid


# ─────────────────────────────────────────────────────────────────────────────
# 8. PUBLIC ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def get_elevation_grid(
    place_name: str,
    grid_size: int = 50,
    km_radius: float = 10.0,
    debug: bool = False,
):
    """
    Full pipeline: place name → geocode → STAC → COG range-request → elevation grid.

    Args:
        place_name: e.g. "Jasper, Alberta" or "Kelowna, BC"
        grid_size:  output grid dimensions (grid_size × grid_size)
        km_radius:  radius around place centre in km
        debug:      # print all raw TIFF tag IDs and values

    Returns:
        list[list[float]], shape (grid_size, grid_size), elevation in metres.
    """
    bbox_wgs84, lat, lon = geocode_place(place_name, km_radius=km_radius)
    url  = find_dtm_url(bbox_wgs84)
    grid = fetch_cog_window(url, bbox_wgs84, grid_size=grid_size, debug=debug)
    flat = [v for row in grid for v in row]
    return grid