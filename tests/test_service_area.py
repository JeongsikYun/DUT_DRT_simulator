"""Service area from a GeoJSON file (regions.use_service_area); no server files needed.

    python -m unittest tests.test_service_area -v
"""

import json
import math
import tempfile
import unittest
from pathlib import Path

from drt_pipeline import regions, travel
from drt_pipeline.constants import SIX_REGIONS, RegionId

# A 0.2 x 0.2 degree square near Stuttgart with a 0.04 degree square hole in the middle (lon, lat).
SQUARE = [[9.0, 48.7], [9.2, 48.7], [9.2, 48.9], [9.0, 48.9], [9.0, 48.7]]
HOLE = [[9.08, 48.78], [9.12, 48.78], [9.12, 48.82], [9.08, 48.82], [9.08, 48.78]]
ISLAND = [[9.5, 48.7], [9.6, 48.7], [9.6, 48.8], [9.5, 48.8], [9.5, 48.7]]


def write_geojson(folder: str, geometry: dict) -> Path:
    path = Path(folder) / "area.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection",
                                "features": [{"type": "Feature", "properties": {}, "geometry": geometry}]}))
    return path


class ServiceAreaTest(unittest.TestCase):
    def tearDown(self):
        regions._AREA = None
        travel.set_reference_latitude(36.46)

    def test_default_is_daejeon_and_sejong(self):
        self.assertEqual(regions.service_area_record(), {})
        self.assertEqual(regions.map_to_region(36.3504, 127.3845), RegionId.DJ_NW)  # Daejeon city hall
        self.assertEqual(regions.map_to_region(36.70, 127.20), RegionId.SJ_N)
        self.assertEqual(regions.map_to_region(48.80, 9.10), RegionId.OUTSIDE)    # Stuttgart
        self.assertEqual(regions.region_center(RegionId.DJ_SW), (36.2750, 127.3200))
        self.assertAlmostEqual(travel.KM_PER_DEG_LON, 111.32 * math.cos(math.radians(36.46)))

    def test_polygon_with_a_hole(self):
        with tempfile.TemporaryDirectory() as folder:
            record = regions.use_service_area(write_geojson(folder, {"type": "Polygon", "coordinates": [SQUARE, HOLE]}))
        self.assertEqual(regions.map_to_region(36.3504, 127.3845), RegionId.OUTSIDE)  # Daejeon is outside now
        self.assertEqual(regions.map_to_region(48.80, 9.10), RegionId.OUTSIDE)        # inside the hole
        self.assertEqual(regions.map_to_region(48.95, 9.10), RegionId.OUTSIDE)        # north of the square
        self.assertNotEqual(regions.map_to_region(48.72, 9.02), RegionId.OUTSIDE)
        centres = [regions.region_center(zone) for zone in SIX_REGIONS]
        self.assertEqual(len(set(centres)), 6)
        for lat, lon in centres:  # every vehicle start point lies inside the area, none in the hole
            self.assertTrue(48.7 <= lat <= 48.9 and 9.0 <= lon <= 9.2)
            self.assertFalse(48.78 < lat < 48.82 and 9.08 < lon < 9.12)
            self.assertNotEqual(regions.map_to_region(lat, lon), RegionId.OUTSIDE)
        for zone in SIX_REGIONS:  # each centre belongs to its own zone
            self.assertEqual(regions.map_to_region(*regions.region_center(zone)), zone)
        self.assertEqual(sorted(record["service_area_zone_centres"]), sorted(z.value for z in SIX_REGIONS))
        self.assertAlmostEqual(record["service_area_reference_lat"], 48.8, places=2)
        self.assertAlmostEqual(travel.KM_PER_DEG_LON, 111.32 * math.cos(math.radians(48.8)), places=1)
        with self.assertRaises(ValueError):
            regions.region_center(RegionId.OUTSIDE)

    def test_same_area_gives_the_same_start_points(self):
        with tempfile.TemporaryDirectory() as folder:
            path = write_geojson(folder, {"type": "Polygon", "coordinates": [SQUARE, HOLE]})
            first = regions.use_service_area(path)["service_area_zone_centres"]
            self.assertEqual(regions.use_service_area(path)["service_area_zone_centres"], first)

    def test_multipolygon_and_open_rings(self):
        island_open = ISLAND[:-1]  # a ring without the repeated first point is closed when read
        with tempfile.TemporaryDirectory() as folder:
            regions.use_service_area(write_geojson(folder, {"type": "MultiPolygon",
                                                            "coordinates": [[SQUARE], [island_open]]}))
        self.assertNotEqual(regions.map_to_region(48.75, 9.55), RegionId.OUTSIDE)
        self.assertEqual(regions.map_to_region(48.75, 9.35), RegionId.OUTSIDE)  # between the two parts

    def test_bad_files_stop(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                regions.use_service_area(write_geojson(folder, {"type": "Point", "coordinates": [9.1, 48.8]}))
            with self.assertRaises(ValueError):  # latitude and longitude swapped: 127 is no latitude
                regions.use_service_area(write_geojson(folder, {"type": "Polygon", "coordinates": [
                    [[36.2, 127.2], [36.4, 127.2], [36.4, 127.4], [36.2, 127.4], [36.2, 127.2]]]}))
        self.assertEqual(regions.service_area_record(), {})


if __name__ == "__main__":
    unittest.main()
