"""Objective files of solver v4 (``global_v4``) and the slow reference evaluation of a route plan.

    cost = passenger_time    * passenger minutes (drop-off - call)
         + wait_min_extra    * wait minutes (pickup - call)
         + vehicle_km        * vehicle km
         + deadhead_km_extra * vehicle km driven empty
         + vehicle_drive_min * vehicle driving minutes
         + near_deadline_min * minutes inside the near-deadline buffer

With ``passenger_basis`` "delay" the direct pickup -> drop-off OD time is
subtracted from every passenger's minutes; "raw" leaves them as they are.
An objective is one JSON file, ``objectives/<name>.json``.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from . import travel as TR

OBJECTIVES_DIR = Path(__file__).resolve().parents[1] / "objectives"
WEIGHTS = (
    "passenger_time", "wait_min_extra", "vehicle_km",
    "deadhead_km_extra", "vehicle_drive_min", "near_deadline_min",
)
KEYS = {"name", "note", "passenger_basis", *WEIGHTS}
COST_FORMULA = (
    "passenger_time*passenger_min + wait_min_extra*wait_min + vehicle_km*vehicle_km + "
    "deadhead_km_extra*deadhead_km + vehicle_drive_min*vehicle_drive_min + "
    "near_deadline_min*near_deadline_min; passenger_min is drop-off - call, "
    "minus the direct OD time when passenger_basis is delay"
)


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate keys: {sorted(k for k in set(keys) if keys.count(k) > 1)}")
    return dict(pairs)


def load_objective(name_or_path) -> Dict[str, Any]:
    """Read and validate an objective; a name means ``objectives/<name>.json``.

    Any unknown, missing or malformed entry is an error: nothing falls back to
    a default.  The result adds the file's ``path`` and ``sha256``.
    """
    path = Path(name_or_path)
    if path.suffix != ".json":
        path = OBJECTIVES_DIR / f"{name_or_path}.json"
    raw = path.read_bytes()
    try:
        obj = json.loads(raw, object_pairs_hook=_no_duplicates)
        if not isinstance(obj, dict) or set(obj) != KEYS:
            keys = set(obj) if isinstance(obj, dict) else set()
            raise ValueError(f"unknown entries {sorted(keys - KEYS)}, missing entries {sorted(KEYS - keys)}")
        if obj["name"] != path.stem:
            raise ValueError(f"name {obj['name']!r} differs from the file name")
        if not isinstance(obj["note"], str) or not obj["note"].strip():
            raise ValueError("note must say where the values come from")
        if obj["passenger_basis"] not in ("raw", "delay"):
            raise ValueError("passenger_basis must be raw or delay")
        for key in WEIGHTS:
            value = obj[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be a finite number >= 0, not {value!r}")
            obj[key] = float(value)
    except ValueError as exc:
        raise ValueError(f"objective file {path}: {exc}") from None
    return {**obj, "path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest()}


def reference_components(
    route_plan: Dict[int, List[Tuple[str, int]]],
    requests: Sequence[Dict[str, Any]],
    vehicles: Sequence[Dict[str, Any]],
    near_deadline_buffer_min: float,
    stop_time_min: float = 0.0,
) -> Dict[str, float]:
    """Follow every route of a plan stop by stop with ``travel()`` and sum the cost components.

    Slow, and shares no code with the solver kernel: it is the check of the
    cost the solver reports.  ``late_dropoffs`` counts drop-offs after the
    choice deadline (the solver never plans one).  With ``stop_time_min`` the
    vehicle leaves a stop (pickups / drop-offs at the same coordinates) that
    long after the last of them, and ``vehicle_drive_min`` includes those minutes.
    """
    req = {int(r["req_id"]): r for r in requests}
    veh = {int(v["veh_id"]): v for v in vehicles}
    buffer = max(0.0, float(near_deadline_buffer_min))
    out = dict.fromkeys(
        ("passenger_min", "direct_min", "wait_min", "vehicle_km", "deadhead_km",
         "vehicle_drive_min", "near_deadline_min"), 0.0)
    out["late_dropoffs"] = 0
    for vid, stops in route_plan.items():
        v = veh[int(vid)]
        t = float(v["start_time_min"])
        at = (float(v["start_lat"]), float(v["start_lon"]))
        onboard = 0
        at_stop = False
        for kind, rid in stops:
            r = req[int(rid)]
            pickup = (float(r["pickup_lat"]), float(r["pickup_lon"]))
            drop = (float(r["drop_lat"]), float(r["drop_lon"]))
            to = pickup if kind == "PU" else drop
            km, minutes = TR.travel(at[0], at[1], to[0], to[1])
            if at_stop and to != at:
                minutes += stop_time_min
            at_stop = True
            out["vehicle_km"] += km
            out["vehicle_drive_min"] += minutes
            if onboard == 0:
                out["deadhead_km"] += km
            t += minutes
            at = to
            call = float(r["call_time_min"])
            if kind == "PU":
                t = max(t, call)
                out["wait_min"] += t - call
                onboard += 1
            else:
                onboard -= 1
                out["passenger_min"] += t - call
                out["direct_min"] += TR.travel(pickup[0], pickup[1], drop[0], drop[1])[1]
                deadline = r.get("choice_deadline_min")
                deadline = float(r["latest_min"] if deadline in (None, "") or not math.isfinite(float(deadline)) else deadline)
                if t > deadline:
                    out["late_dropoffs"] += 1
                else:
                    out["near_deadline_min"] += max(0.0, buffer - (deadline - t))
    return out


def reference_cost(objective: Dict[str, Any], c: Dict[str, float]) -> float:
    """The objective's cost of the components returned by :func:`reference_components`."""
    passenger = c["passenger_min"] - (c["direct_min"] if objective["passenger_basis"] == "delay" else 0.0)
    return (
        objective["passenger_time"] * passenger
        + objective["wait_min_extra"] * c["wait_min"]
        + objective["vehicle_km"] * c["vehicle_km"]
        + objective["deadhead_km_extra"] * c["deadhead_km"]
        + objective["vehicle_drive_min"] * c["vehicle_drive_min"]
        + objective["near_deadline_min"] * c["near_deadline_min"]
    )
