"""OD pack: ``travel()`` for every directed pair of a fixed coordinate list, in memory-mappable files.

The v3 solver (``global_solver.HourProblem``) cuts its hour matrices out of a
pack instead of asking the shared OD database pair by pair.  A pack is a folder
written by ``scripts/v3_build_od_pack.py``:

  coords.npy     (n, 2) float64   lat, lon exactly as the solver passes them to travel()
  dist_km.npy    (n, n) float64   dist_km[i, j], time_min[i, j] == travel(*coords[i], *coords[j])
  time_min.npy   (n, n) float64
  pack.json      coordinate count and hash, source OD database, Stage0 folders, build time

Coordinates are the raw floats, not the four-decimal OD keys, so the equality
with ``travel()`` holds by definition.  A run can use any pack that contains
all of its coordinates.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

Coord = Tuple[float, float]


def coords_sha256(coords: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(coords, dtype="<f8").tobytes()).hexdigest()


class ODPack:
    """Read-only view of one pack; the two matrices stay on disk (memory-mapped)."""

    def __init__(self, path) -> None:
        self.path = Path(path).resolve()
        self.meta = json.loads((self.path / "pack.json").read_text())
        coords = np.load(self.path / "coords.npy")
        self.coords_sha256 = coords_sha256(coords)
        self.dist = np.load(self.path / "dist_km.npy", mmap_mode="r")
        self.time = np.load(self.path / "time_min.npy", mmap_mode="r")
        n = len(coords)
        if self.coords_sha256 != self.meta["coords_sha256"] or self.dist.shape != (n, n) or self.time.shape != (n, n):
            raise ValueError(f"OD pack {self.path} is damaged: its files do not match pack.json")
        self.index = {(lat, lon): i for i, (lat, lon) in enumerate(coords.tolist())}

    def matrices(self, origins: Sequence[Coord], destinations: Sequence[Coord]) -> Tuple[List[List[float]], List[List[float]]]:
        """``(dist_km, time_min)`` as nested lists; a coordinate outside the pack is an error, never an approximation."""
        try:
            rows = [self.index[c] for c in origins]
            cols = [self.index[c] for c in destinations]
        except KeyError as exc:
            raise KeyError(f"coordinate {exc.args[0]} is not in OD pack {self.path}") from None
        cut = np.ix_(rows, cols)
        return self.dist[cut].tolist(), self.time[cut].tolist()
