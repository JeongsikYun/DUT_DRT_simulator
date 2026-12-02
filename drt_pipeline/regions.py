"""대전/세종 사각형 서비스 권역 + 6개 Region 분할.

요구사항 반영:
- 대전/세종 bbox 밖은 OUTSIDE
- bbox 중첩 시 대전 우선
- 세종: 위도 centroid 기준 북/남 2분할
- 대전: centroid(lat,lon) 기준 4분면
- 초기 차량 배치는 각 sub-rectangle(6개)의 중앙점
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import travel
from .constants import SIX_REGIONS, RegionId


# Daejeon bbox
DJ_LAT_MIN = 36.1831
DJ_LAT_MAX = 36.5000
DJ_LON_MIN = 127.2466
DJ_LON_MAX = 127.5597

# Sejong bbox
SJ_LAT_MIN = 36.3680
SJ_LAT_MAX = 36.7370
SJ_LON_MIN = 127.0650
SJ_LON_MAX = 127.4081

# Split points (사용자 제공) -> 이제 Centroid (대표점) 기반 보로노이 분할로 변경됨
DJ_CENTERS = {
    RegionId.DJ_SW: (36.2750, 127.3200),
    RegionId.DJ_SE: (36.2750, 127.4600),
    RegionId.DJ_NW: (36.4250, 127.3200),
    RegionId.DJ_NE: (36.4250, 127.4600),
}

SJ_CENTERS = {
    RegionId.SJ_S: (36.4735, 127.2365),
    RegionId.SJ_N: (36.6580, 127.2365),
}


def in_rect(lat: float, lon: float, lat_min: float, lat_max: float, lon_min: float, lon_max: float) -> bool:
    return (lat_min <= lat <= lat_max) and (lon_min <= lon <= lon_max)


# ---------------------------------------------------------------- another service area (GeoJSON)
# use_service_area() replaces the Daejeon and Sejong rectangles by the polygons of a GeoJSON file.  The six zones keep
# their labels (DJ_SW ... SJ_N) as internal names; their centres, where the vehicles start, are computed from the area.
_AREA: Optional[Dict] = None
_GRID = 150  # grid points per side over the area's bounding box, for the zone centres


def _polygons(geojson: Dict) -> List[List[np.ndarray]]:
    """Polygon and MultiPolygon geometries of a FeatureCollection, Feature or geometry; each polygon is its rings
    (exterior first, then holes) as (n, 2) arrays of lon, lat with the first point repeated at the end."""
    if geojson.get("type") == "FeatureCollection":
        geometries = [f.get("geometry") or {} for f in geojson.get("features", [])]
    elif geojson.get("type") == "Feature":
        geometries = [geojson.get("geometry") or {}]
    else:
        geometries = [geojson]
    polygons = []
    for geometry in geometries:
        kind, coords = geometry.get("type"), geometry.get("coordinates")
        for polygon in ([coords] if kind == "Polygon" else coords if kind == "MultiPolygon" else []):
            rings = []
            for ring in polygon:
                ring = np.asarray(ring, dtype=float)[:, :2]
                if len(ring) < 3:
                    raise ValueError("a polygon ring needs at least three points")
                if not np.array_equal(ring[0], ring[-1]):
                    ring = np.vstack([ring, ring[:1]])
                rings.append(ring)
            polygons.append(rings)
    if not polygons:
        raise ValueError("the service area file has no Polygon or MultiPolygon geometry")
    return polygons


def _in_ring(ring: np.ndarray, lat: float, lon: float) -> bool:
    """Even-odd ray casting: does the ray from the point towards east cross the ring an odd number of times?"""
    x0, y0, x1, y1 = ring[:-1, 0], ring[:-1, 1], ring[1:, 0], ring[1:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        crossing = ((y0 > lat) != (y1 > lat)) & (lon < (x1 - x0) * (lat - y0) / (y1 - y0) + x0)
    return bool(np.count_nonzero(crossing) % 2)


def _in_area(lat: float, lon: float) -> bool:
    for (lon_min, lat_min, lon_max, lat_max), rings in _AREA["polygons"]:
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max and _in_ring(rings[0], lat, lon) \
                and not any(_in_ring(hole, lat, lon) for hole in rings[1:]):
            return True
    return False


def _zone_centres(points: np.ndarray, x_scale: float) -> List[Tuple[float, float]]:
    """Six k-means centres of grid points inside the area, each moved to its nearest inside point, ordered south to
    north.  The first centre is the point nearest the mean, each next one the point farthest from those chosen."""
    xy = np.column_stack([points[:, 0], points[:, 1] * x_scale])
    centres = [xy[np.argmin(((xy - xy.mean(axis=0)) ** 2).sum(axis=1))]]
    while len(centres) < len(SIX_REGIONS):
        nearest = np.min([((xy - c) ** 2).sum(axis=1) for c in centres], axis=0)
        centres.append(xy[np.argmax(nearest)])
    centres = np.array(centres)
    for _ in range(200):
        label = np.argmin(((xy[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2), axis=1)
        moved = np.array([xy[label == k].mean(axis=0) if np.any(label == k) else centres[k] for k in range(len(centres))])
        if np.allclose(moved, centres, rtol=0.0, atol=1e-12):
            break
        centres = moved
    snapped = [points[np.argmin(((xy - c) ** 2).sum(axis=1))] for c in centres]
    return sorted((round(float(lat), 6), round(float(lon), 6)) for lat, lon in snapped)


def use_service_area(path) -> Dict:
    """Serve DRT inside the polygons of a GeoJSON file (WGS84 lon, lat) instead of the Daejeon and Sejong rectangles.

    The zone centres depend only on the area, so every scenario of one area starts its vehicles at the same six
    points.  The Manhattan fallback of travel() measures east-west km at the area's latitude.  Returns
    service_area_record().
    """
    global _AREA
    path = Path(path)
    raw = path.read_bytes()
    polygons = _polygons(json.loads(raw))
    boxes = [(r[0][:, 0].min(), r[0][:, 1].min(), r[0][:, 0].max(), r[0][:, 1].max()) for r in polygons]
    lon_min, lat_min = min(b[0] for b in boxes), min(b[1] for b in boxes)
    lon_max, lat_max = max(b[2] for b in boxes), max(b[3] for b in boxes)
    if not (-90 <= lat_min <= lat_max <= 90 and -180 <= lon_min <= lon_max <= 180):
        raise ValueError(f"{path}: coordinates must be longitude, latitude in degrees (WGS84)")
    _AREA = {"polygons": list(zip(boxes, polygons))}
    grid = [(lat, lon) for lat in np.linspace(lat_min, lat_max, _GRID) for lon in np.linspace(lon_min, lon_max, _GRID)]
    inside = np.array([p for p in grid if _in_area(*p)])
    if len(inside) < 10 * len(SIX_REGIONS):
        _AREA = None
        raise ValueError(f"{path}: the service area is too small or thin to place six vehicle start points")
    reference_lat = float(inside[:, 0].mean())
    centres = _zone_centres(inside, math.cos(math.radians(reference_lat)))
    _AREA.update(path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest(), reference_lat=reference_lat,
                 x_scale=math.cos(math.radians(reference_lat)), centres=dict(zip(SIX_REGIONS, centres)))
    travel.set_reference_latitude(reference_lat)
    return service_area_record()


def service_area_record() -> Dict:
    """run_config entries of the service area; empty for the Daejeon and Sejong rectangles."""
    if _AREA is None:
        return {}
    return {"service_area_file": _AREA["path"], "service_area_sha256": _AREA["sha256"],
            "service_area_reference_lat": round(_AREA["reference_lat"], 6),
            "service_area_zone_centres": {zone.value: list(c) for zone, c in _AREA["centres"].items()}}


def map_to_region(lat: float, lon: float) -> RegionId:
    """위경도를 6개 지역 + OUTSIDE로 매핑.

    - 중첩 시 대전 우선: in_dj를 먼저 검사.
    - 직선 커팅이 아닌, 각 클러스터 중심점과의 최단거리(보로노이) 맵핑 수행
    - use_service_area() 뒤에는 그 영역 안이면 가장 가까운 zone centre, 밖이면 OUTSIDE.
    """
    if _AREA is not None:
        if not _in_area(lat, lon):
            return RegionId.OUTSIDE
        k = _AREA["x_scale"]
        return min(_AREA["centres"], key=lambda z: (lat - _AREA["centres"][z][0]) ** 2
                   + ((lon - _AREA["centres"][z][1]) * k) ** 2)
    in_dj = in_rect(lat, lon, DJ_LAT_MIN, DJ_LAT_MAX, DJ_LON_MIN, DJ_LON_MAX)
    in_sj = in_rect(lat, lon, SJ_LAT_MIN, SJ_LAT_MAX, SJ_LON_MIN, SJ_LON_MAX)

    if in_dj:
        best_r = RegionId.OUTSIDE
        best_d = float('inf')
        for r_id, (c_lat, c_lon) in DJ_CENTERS.items():
            dist = abs(lat - c_lat) + abs(lon - c_lon)
            if dist < best_d:
                best_d = dist
                best_r = r_id
        return best_r

    if in_sj:
        best_r = RegionId.OUTSIDE
        best_d = float('inf')
        for r_id, (c_lat, c_lon) in SJ_CENTERS.items():
            dist = abs(lat - c_lat) + abs(lon - c_lon)
            if dist < best_d:
                best_d = dist
                best_r = r_id
        return best_r

    return RegionId.OUTSIDE


def region_center(region: RegionId) -> Tuple[float, float]:
    """각 구역의 맵핑 중심점. 초기 차량 배치 등에 동일하게 사용됨."""
    if _AREA is not None:
        if region in _AREA["centres"]:
            return _AREA["centres"][region]
        raise ValueError(f"Region center undefined for: {region}")
    if region in DJ_CENTERS:
        return DJ_CENTERS[region]
    if region in SJ_CENTERS:
        return SJ_CENTERS[region]
    raise ValueError(f"Region center undefined for: {region}")
