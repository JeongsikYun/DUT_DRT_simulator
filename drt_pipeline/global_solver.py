"""Solver v3 (``global_v3``): one deterministic whole-hour ALNS over every vehicle and request.

Runtime-v2 splits an hour into 21 region-pair groups and re-simulates a whole
route for every insertion candidate.  This module solves the hour as a single
problem on a per-hour travel matrix and keeps prefix route states, so an
insertion (i, j) is evaluated from position i onwards only.

The route cost is the quality-profile ``search_cost`` of
``alns_sa.simulate_route``.  Choice deadlines are hard constraints in the
search.  Termination is an iteration budget, never wall-clock time, so equal
inputs and seed give an equal route plan.

Solver v4 (``global_v4``) is the same search with the route cost weights read
from an objective file (``objective.py``); ``global_v3`` uses ``V3_OBJECTIVE``.
"""

from __future__ import annotations

import math
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import alns_sa as A
from . import travel as TR
from .objective import COST_FORMULA, reference_components, reference_cost

INF = math.inf

# Search settings fixed by the calibration in
# reports/v3_global_solver/V3_VALIDATION_REPORT.md (section 6.1).
REMOVAL_OPERATORS = ("random", "shaw")  # one is drawn uniformly per iteration
REMOVAL_COUNT_RANGE = (8, 24)
REGRET_K_CHOICES = (2, 3)  # regret degree of the repair, drawn per iteration
SA_T0 = 30.0
SA_T_END = 0.05
UNASSIGNED_RETRY_PER_ITERATION = 9
# Hour budget = clamp(round(DEFAULT_ITERS_PER_REQUEST * requests), DEFAULT_MIN_ITERS, DEFAULT_MAX_ITERS).
DEFAULT_ITERS_PER_REQUEST = 8.0
DEFAULT_MIN_ITERS = 100
DEFAULT_MAX_ITERS = 6000
SEED_FORMULA = 'random.Random(f"global_v3:{seed_base}:{hour}")'  # global_v4 keeps the same seeds
# Seconds a vehicle stays at a stop when no stop time is given.  global_v3 keeps the v3 results (no stop
# time); Runtime-v2 has no stop time at all.
DEFAULT_STOP_TIME_SEC = {"runtime_v2": 0.0, "global_v3": 0.0, "global_v4": 30.0}
# The objective of global_v3: the quality-profile weights it shares with Runtime-v2.
V3_OBJECTIVE = {
    "passenger_time": 1.0, "wait_min_extra": 0.0, "vehicle_km": A._TOTAL_VMT_WEIGHT,
    "deadhead_km_extra": A._DEADHEAD_WEIGHT, "vehicle_drive_min": 0.0,
    "near_deadline_min": A._NEAR_DEADLINE_WEIGHT, "passenger_basis": "raw",
}

IGNORED_RUNTIME_V2_ARGS = [
    "workers (still used by the OD-cache build)", "shared_executor_factory",
    "alns_iter_cap", "init_*", "fleet_target_strategy", "rebalancing_strategy",
    "portfolio_replicas", "global_rescue*", "adaptive_global_rescue*",
    "sa_*", "quality_stagnation_stop", "quality_regret_k",
    "quality_unassigned_repair_limit", "quality_reheat*",
    "quality_choice_loss_acceptance_cap", "alns_selective_route_reevaluation",
    "alns_lightweight_eval_only", "alns_true_regret2",
    "alns_noop_operator_adaptation", "alns_t0_samples", "global_rescue_t0_samples",
    "alns_quality_profile (v3 always uses the quality objective)",
    "winner_only_materialization (v3 always applies the selected plan through it)",
]


def iteration_budget(n_requests: int, per_request: float, min_iters: int, max_iters: int) -> int:
    """Deterministic search budget of one hour."""
    return max(int(min_iters), min(int(max_iters), round(float(per_request) * int(n_requests))))


def run_config_entries(
    *,
    rejection_penalty: float,
    choice_miss_penalty: float,
    choice_excess_weight: float,
    near_deadline_buffer_min: float,
    objective: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """The ``v3_*`` keys that describe the solver in ``metrics/run_config.json``.

    With a v4 ``objective`` the cost entries describe that objective.
    """
    o = objective or V3_OBJECTIVE
    return {
        "v3_seed_formula": SEED_FORMULA,
        "v3_archive_order": (
            "(unassigned_count, scalar_search_cost); Runtime-v2 archives by the "
            "lexicographic SolutionScore instead"
        ),
        "v3_objective_constants": {
            "route_cost": (
                "passenger_time_min + choice_miss_penalty*misses + "
                "choice_excess_weight*excess_min + near_deadline_weight*near_deadline_min + "
                "deadhead_weight*deadhead_km + total_vmt_weight*total_km "
                "(= alns_sa.simulate_route search_cost, quality profile)"
            ) if objective is None else COST_FORMULA,
            "choice_deadline": "hard constraint in the search (no served request is dropped late)",
            "choice_miss_penalty": float(choice_miss_penalty),
            "choice_excess_weight": float(choice_excess_weight),
            "near_deadline_buffer_min": max(0.0, float(near_deadline_buffer_min)),
            "near_deadline_weight": o["near_deadline_min"],
            "deadhead_weight": o["deadhead_km_extra"],
            "total_vmt_weight": o["vehicle_km"],
            "unassigned_cost": float(choice_miss_penalty) + float(rejection_penalty),
            "horizon_min": A.HORIZON_MIN,
        },
        "v3_search_settings": {
            "removal_operators": list(REMOVAL_OPERATORS),
            "removal_count_range": list(REMOVAL_COUNT_RANGE),
            "unassigned_retry_per_iteration": UNASSIGNED_RETRY_PER_ITERATION,
            "repair": "regret-k over all vehicles and all positions",
            "regret_k_choices": list(REGRET_K_CHOICES),
            "sa_t0": SA_T0,
            "sa_t_end": SA_T_END,
            "sa_cooling": "geometric from sa_t0 to sa_t_end over the hour budget",
            "processes": 1,
        },
        "v3_ignored_runtime_v2_args": list(IGNORED_RUNTIME_V2_ARGS),
    }


# A prefix state is the tuple
# (time, location node, load, km, deadhead km, passenger min, misses, excess min, near-deadline min,
#  extra cost).  The extra cost is wait_min_extra * passenger wait - vehicle_drive_min * (start time
#  + vehicle idle time), so adding vehicle_drive_min * time gives the driving-time cost.
State = Tuple[float, int, int, float, float, float, int, float, float, float]


class HourProblem:
    """Travel matrices, per-node request data, the insertion kernel and the search for one hour.

    Nodes are numbered: vehicle start k -> k, request r pickup -> V + 2r,
    drop-off -> V + 2r + 1.  A route is a list of node numbers.  Route lists
    are never mutated in place, so solutions share them freely.
    """

    def __init__(
        self,
        requests: Sequence[Dict[str, Any]],
        vehicles: Sequence[Dict[str, Any]],
        *,
        rejection_penalty: float,
        choice_miss_penalty: float,
        choice_excess_weight: float,
        near_deadline_buffer_min: float,
        od_pack=None,
        objective: Optional[Dict[str, Any]] = None,
        stop_time_min: float = 0.0,
    ) -> None:
        req_map, vehs = A._build_problem_objects(list(requests), list(vehicles))
        self.vehs = vehs
        self.rids = sorted(req_map)
        V = self.V = len(vehs)
        n = self.n = len(self.rids)
        N = V + 2 * n
        self.cap = [v.cap for v in vehs]
        self.start_t = [v.start_time_min for v in vehs]
        # Rolling-horizon hook: passengers already on board at the start of the hour.
        self.load0 = [0] * V
        self.miss_penalty = float(choice_miss_penalty)
        self.excess_weight = float(choice_excess_weight)
        self.near_buffer = max(0.0, float(near_deadline_buffer_min))
        self.unassigned_cost = self.miss_penalty + float(rejection_penalty)
        o = objective or V3_OBJECTIVE
        self.pass_w = float(o["passenger_time"])
        self.wait_w = float(o["wait_min_extra"])
        self.vmt_w = float(o["vehicle_km"])
        self.dead_w = float(o["deadhead_km_extra"])
        self.drive_w = float(o["vehicle_drive_min"])
        self.near_w = float(o["near_deadline_min"])
        # The kernel skips the wait and driving-time bookkeeping when neither is priced.
        self.extra = self.wait_w != 0.0 or self.drive_w != 0.0
        self.horizon = A.HORIZON_MIN

        self.is_pu = [False] * N
        self.req_of = [-1] * N
        self.call = [0.0] * N
        self.dl = [0.0] * N
        coords = [(v.start_lat, v.start_lon) for v in vehs]
        for rk, rid in enumerate(self.rids):
            q = req_map[rid]
            p = V + 2 * rk
            self.is_pu[p] = True
            self.req_of[p] = self.req_of[p + 1] = rk
            self.call[p] = self.call[p + 1] = q.call_time_min
            self.dl[p] = self.dl[p + 1] = A._choice_deadline(q)
            coords += [(q.pickup_lat, q.pickup_lon), (q.drop_lat, q.drop_lon)]

        if od_pack is not None:
            # The same matrices as the travel() loop below, cut out of an OD
            # pack (od_pack.ODPack) without asking the OD database.
            dd, tt = od_pack.matrices(coords, coords[V:])
            unused = [0.0] * V
            self.DD = [unused + row for row in dd]
            self.TT = [unused + row for row in tt]
        else:
            # Every value comes from the existing travel() path.  Nothing travels
            # to a vehicle start node, so those columns stay unused.
            travel = TR.travel
            self.DD = DD = [[0.0] * N for _ in range(N)]
            self.TT = TT = [[0.0] * N for _ in range(N)]
            # One read transaction for the whole matrix.  Outside a transaction
            # SQLite takes and releases a shared lock for every lookup, and with
            # many runs on one OD file the kernel stalls on that lock (130 runs:
            # 2.9 ms per lookup instead of 0.04 ms).  Nothing is written.
            conn = TR._get_od_connection()
            if conn is not None and conn.in_transaction:
                conn = None
            if conn is not None:
                conn.execute("BEGIN")
            try:
                for a in range(N):
                    la, lo = coords[a]
                    da, ta = DD[a], TT[a]
                    for b in range(V, N):
                        da[b], ta[b] = travel(la, lo, coords[b][0], coords[b][1])
            finally:
                if conn is not None:
                    conn.execute("ROLLBACK")

        # Passenger minutes of a drop-off are counted from base[node]: the call
        # time (raw), or the call time plus the direct OD time (delay).
        self.base = self.call
        if o["passenger_basis"] == "delay":
            self.base = [
                c + self.TT[nd - 1][nd] if nd >= V and not self.is_pu[nd] else c
                for nd, c in enumerate(self.call)
            ]

        # A vehicle leaves a stop ``stop_time_min`` after its last pickup or
        # drop-off there (a stop: nodes at the same coordinates), so the stop time
        # is part of every move from a request node to other coordinates.  The
        # sum is formed as in ``simulate_route``: travel time + stop time.
        if stop_time_min:
            for a in range(V, N):
                row, here = self.TT[a], coords[a]
                for b in range(V, N):
                    if coords[b] != here:
                        row[b] += stop_time_min

    # ------------------------------------------------------------------ kernel
    def prefix(self, vk: int, nodes: List[int]) -> List[State]:
        """Route state at the vehicle start and after every stop."""
        DD, TT, is_pu, call, dl, base = self.DD, self.TT, self.is_pu, self.call, self.dl, self.base
        NB, X, WAITW, DRVW = self.near_buffer, self.extra, self.wait_w, self.drive_w
        t = self.start_t[vk]
        loc = vk
        load = self.load0[vk]
        km = dead = pt = exc = near = 0.0
        ex = 0.0 - DRVW * t
        miss = 0
        P = [(t, loc, load, km, dead, pt, miss, exc, near, ex)]
        for nd in nodes:
            dist = DD[loc][nd]
            km += dist
            if load == 0:
                dead += dist
            arr = t + TT[loc][nd]
            if is_pu[nd]:
                c = call[nd]
                if arr >= c:
                    t = arr
                    if X:
                        ex += WAITW * (arr - c)
                else:
                    t = c
                    if X:
                        ex -= DRVW * (c - arr)
                load += 1
            else:
                t = arr
                load -= 1
                pt += t - base[nd]
                e = t - dl[nd]
                if e > 0:
                    miss += 1
                    exc += e
                else:
                    r = NB - (dl[nd] - t)
                    if r > 0:
                        near += r
            loc = nd
            P.append((t, loc, load, km, dead, pt, miss, exc, near, ex))
        return P

    def state_cost(self, s: State) -> float:
        """Cost of a route that ends in state ``s``.

        With ``V3_OBJECTIVE`` this is ``simulate_route(...).search_cost``, bit for
        bit: the passenger weight is 1 and the wait and driving-time part is skipped.
        """
        c = (
            self.pass_w * s[5]
            + self.miss_penalty * s[6]
            + self.excess_weight * s[7]
            + self.near_w * s[8]
            + self.dead_w * s[4]
            + self.vmt_w * s[3]
        )
        if self.extra:
            c += s[9] + self.drive_w * s[0]
        return c

    def best_insertion(
        self,
        vk: int,
        nodes: List[int],
        P: List[State],
        rk: int,
        hard: bool = True,
        collect: Optional[Dict[Tuple[int, int], float]] = None,
    ) -> Tuple[float, int, int]:
        """Cheapest ``(new route cost, i, j)`` for adding request ``rk`` to one route.

        The pickup goes before original stop ``i`` and the drop-off before
        original stop ``j`` (``j >= i``).  ``hard=True`` rejects every position
        that drops anyone after their choice deadline (production).
        ``hard=False`` prices misses exactly like ``simulate_route`` (tests);
        ``collect`` then receives the cost of every feasible position.
        """
        DD, TT, is_pu, call, dl, base = self.DD, self.TT, self.is_pu, self.call, self.dl, self.base
        MISS, EXC, NB = self.miss_penalty, self.excess_weight, self.near_buffer
        NEARW, DEADW, VMTW, HZ = self.near_w, self.dead_w, self.vmt_w, self.horizon
        PASSW, X, WAITW, DRVW = self.pass_w, self.extra, self.wait_w, self.drive_w
        n = len(nodes)
        p = self.V + 2 * rk
        d = p + 1
        c_r = call[p]
        b_r = base[d]
        dl_r = dl[p]
        cp = self.cap[vk]
        best = INF
        bi = bj = -1
        for i in range(n + 1):
            t, loc, load, km, dead, pt, miss, exc, near, ex = P[i]
            if hard and t > dl_r:
                break  # stop times never decrease along a route
            if load + 1 > cp:
                continue
            dist = DD[loc][p]
            km += dist
            if load == 0:
                dead += dist
            arr = t + TT[loc][p]
            if arr >= c_r:
                t = arr
                if X:
                    ex += WAITW * (arr - c_r)
            else:
                t = c_r
                if X:
                    ex -= DRVW * (c_r - arr)
            if t > HZ or (hard and t > dl_r):
                continue
            # State after the pickup, advanced stop by stop while rk stays on board.
            tm, lm, ldm, kmm, ptm, mm, em, nm, gm = t, p, load + 1, km, pt, miss, exc, near, ex
            for j in range(i, n + 1):
                t2 = tm + TT[lm][d]
                e2 = t2 - dl_r
                if t2 <= HZ and not (hard and e2 > 0):
                    k2 = kmm + DD[lm][d]
                    pt2 = ptm + (t2 - b_r)
                    m2, x2, n2 = mm, em, nm
                    if e2 > 0:
                        m2 += 1
                        x2 += e2
                    else:
                        r = NB - (dl_r - t2)
                        if r > 0:
                            n2 += r
                    tt, ll, ld, dd2, g2, ok = t2, d, ldm - 1, dead, gm, True
                    for k in range(j, n):
                        nd = nodes[k]
                        dist = DD[ll][nd]
                        k2 += dist
                        if ld == 0:
                            dd2 += dist
                        arr = tt + TT[ll][nd]
                        if is_pu[nd]:
                            c2 = call[nd]
                            if arr >= c2:
                                tt = arr
                                if X:
                                    g2 += WAITW * (arr - c2)
                            else:
                                tt = c2
                                if X:
                                    g2 -= DRVW * (c2 - arr)
                            ld += 1
                        else:
                            tt = arr
                            ld -= 1
                            pt2 += tt - base[nd]
                            e3 = tt - dl[nd]
                            if e3 > 0:
                                if hard:
                                    ok = False
                                    break
                                m2 += 1
                                x2 += e3
                            else:
                                r = NB - (dl[nd] - tt)
                                if r > 0:
                                    n2 += r
                        if tt > HZ:
                            ok = False
                            break
                        ll = nd
                    if ok:
                        c = PASSW * pt2 + MISS * m2 + EXC * x2 + NEARW * n2 + DEADW * dd2 + VMTW * k2
                        if X:
                            c += g2 + DRVW * tt
                        if collect is not None:
                            collect[(i, j)] = c
                        if c < best:
                            best, bi, bj = c, i, j
                if j == n:
                    break
                nd = nodes[j]
                kmm += DD[lm][nd]
                arr = tm + TT[lm][nd]
                if is_pu[nd]:
                    c2 = call[nd]
                    if arr >= c2:
                        tm = arr
                        if X:
                            gm += WAITW * (arr - c2)
                    else:
                        tm = c2
                        if X:
                            gm -= DRVW * (c2 - arr)
                    ldm += 1
                    if ldm > cp:
                        break
                else:
                    tm = arr
                    ldm -= 1
                    ptm += tm - base[nd]
                    e3 = tm - dl[nd]
                    if e3 > 0:
                        if hard:
                            break
                        mm += 1
                        em += e3
                    else:
                        r = NB - (dl[nd] - tm)
                        if r > 0:
                            nm += r
                if tm > HZ or (hard and tm > dl_r):
                    break
                lm = nd
        return best, bi, bj

    # ------------------------------------------------------------------ repair / construction
    def repair(
        self,
        R: List[List[int]],
        P: List[List[State]],
        C: List[float],
        where: List[int],
        todo: List[int],
        k: int = 3,
    ) -> List[int]:
        """Regret-k insertion over all vehicles and all positions (k = 3 in the construction).

        Mutates the solution and returns the requests that fit nowhere.  After
        an insertion only the changed vehicle is re-evaluated for the rest.
        """
        V = self.V
        ins = self.best_insertion
        tab = {rk: [ins(vk, R[vk], P[vk], rk) for vk in range(V)] for rk in todo}
        delta = {rk: [b[0] - C[vk] for vk, b in enumerate(row)] for rk, row in tab.items()}
        left = list(todo)
        while left:
            pick = None
            for rk in left:
                s = sorted(delta[rk])
                b = s[0]
                if b == INF:
                    continue
                reg = s[k - 1] - b if len(s) >= k and s[k - 1] < INF else self.unassigned_cost
                if pick is None or reg > pick[0] or (reg == pick[0] and b < pick[1]):
                    pick = (reg, b, rk)
            if pick is None:
                break
            rk = pick[2]
            vk = delta[rk].index(pick[1])
            _, i, j = tab[rk][vk]
            self._insert(R, P, C, where, vk, rk, i, j)
            left.remove(rk)
            for r2 in left:
                b2 = ins(vk, R[vk], P[vk], r2)
                tab[r2][vk] = b2
                delta[r2][vk] = b2[0] - C[vk]
        return left

    def _insert(self, R, P, C, where, vk: int, rk: int, i: int, j: int) -> None:
        nodes = R[vk]
        p = self.V + 2 * rk
        R[vk] = nodes[:i] + [p] + nodes[i:j] + [p + 1] + nodes[j:]
        P[vk] = self.prefix(vk, R[vk])
        C[vk] = self.state_cost(P[vk][-1])
        where[rk] = vk

    def construct(self):
        """Cheapest insertion in deadline order, then regret repair of what is left."""
        V, n = self.V, self.n
        R: List[List[int]] = [[] for _ in range(V)]
        P = [self.prefix(vk, R[vk]) for vk in range(V)]
        C = [self.state_cost(P[vk][-1]) for vk in range(V)]
        where = [-1] * n
        skipped: List[int] = []
        for rk in sorted(range(n), key=lambda x: (self.dl[V + 2 * x], x)):
            best = INF
            arg = None
            for vk in range(V):
                c, i, j = self.best_insertion(vk, R[vk], P[vk], rk)
                if c - C[vk] < best:
                    best, arg = c - C[vk], (vk, i, j)
            if arg is None:
                skipped.append(rk)
            else:
                self._insert(R, P, C, where, arg[0], rk, arg[1], arg[2])
        left = self.repair(R, P, C, where, sorted(skipped)) if skipped else []
        counts = {
            "cheapest_inserted": n - len(skipped),
            "regret_inserted": len(skipped) - len(left),
            "unassigned": len(left),
        }
        return R, P, C, where, counts

    # ------------------------------------------------------------------ removal operators
    def _remove_shaw(self, assigned: List[int], q: int, rng: random.Random) -> List[int]:
        V, call = self.V, self.call
        seed = rng.choice(assigned)
        from_pu, from_do, c0 = self.DD[V + 2 * seed], self.DD[V + 2 * seed + 1], call[V + 2 * seed]
        return sorted(
            assigned,
            key=lambda r: from_pu[V + 2 * r] + from_do[V + 2 * r + 1] + 0.08 * abs(c0 - call[V + 2 * r]),
        )[:q]

    # ------------------------------------------------------------------ search
    def search(
        self,
        R: List[List[int]],
        P: List[List[State]],
        C: List[float],
        where: List[int],
        iterations: int,
        rng: random.Random,
    ):
        """ALNS with SA acceptance; returns the best routes, unassigned requests and statistics.

        A candidate with fewer unassigned requests is always accepted, one with
        more is always rejected, and an equal count is decided by SA on the
        scalar cost.  The archive keeps the best (unassigned count, cost).
        """
        n, req_of, is_pu, dl = self.n, self.req_of, self.is_pu, self.dl
        U = [rk for rk in range(n) if where[rk] < 0]
        cur = (len(U), sum(C))
        best, best_R, best_U, best_it = cur, R[:], U[:], 0
        stats = {op: [0, 0, 0, 0] for op in REMOVAL_OPERATORS}  # calls, accepted, new best, unchanged
        worse = [0, 0]  # candidates with an equal unassigned count and a higher cost: seen, accepted
        # The temperature falls geometrically from SA_T0 to SA_T_END over the budget,
        # so the schedule has the same shape for every hour size.
        T = SA_T0
        cooling = (SA_T_END / SA_T0) ** (1.0 / max(1, int(iterations)))
        done = 0
        for it in range(1, int(iterations) + 1):
            assigned = [rk for rk in range(n) if where[rk] >= 0]
            if not assigned:
                break
            done = it
            q_hi = max(1, min(REMOVAL_COUNT_RANGE[1], len(assigned) // 2))
            q = rng.randint(min(REMOVAL_COUNT_RANGE[0], q_hi), q_hi)
            op = REMOVAL_OPERATORS[rng.randrange(len(REMOVAL_OPERATORS))]
            rem = set(rng.sample(assigned, q) if op == "random" else self._remove_shaw(assigned, q, rng))
            Rn, Pn, Cn, wn = R[:], P[:], C[:], where[:]
            for vk in sorted({where[rk] for rk in rem}):
                nodes = [nd for nd in R[vk] if req_of[nd] not in rem]
                Pv = self.prefix(vk, nodes)
                # Removing a stop can delay later stops where the road network
                # breaks the triangle inequality; drop whoever became late too.
                while Pv[-1][6]:
                    late = {req_of[nd] for k, nd in enumerate(nodes) if not is_pu[nd] and Pv[k + 1][0] > dl[nd]}
                    rem |= late
                    nodes = [nd for nd in nodes if req_of[nd] not in late]
                    Pv = self.prefix(vk, nodes)
                Rn[vk], Pn[vk], Cn[vk] = nodes, Pv, self.state_cost(Pv[-1])
            for rk in rem:
                wn[rk] = -1
            retry = rng.sample(U, min(len(U), UNASSIGNED_RETRY_PER_ITERATION))
            left = self.repair(Rn, Pn, Cn, wn, sorted(rem.union(retry)), rng.choice(REGRET_K_CHOICES))
            Un = sorted(set(U).difference(retry).union(left))
            cand = (len(Un), sum(Cn))
            st = stats[op]
            st[0] += 1
            st[3] += cand == cur
            is_worse = cand[0] == cur[0] and cand[1] > cur[1]
            worse[0] += is_worse
            if cand < cur or (
                cand[0] == cur[0] and rng.random() < math.exp(-(cand[1] - cur[1]) / max(1e-9, T))
            ):
                R, P, C, where, U, cur = Rn, Pn, Cn, wn, Un, cand
                st[1] += 1
                worse[1] += is_worse
                if cand < best:
                    best, best_R, best_U, best_it = cand, R[:], U[:], it
                    st[2] += 1
            T *= cooling
        return best_R, best_U, {
            "iterations": done,
            "best_found_at_iteration": best_it,
            "route_cost": best[1],
            "operator_calls_accepted_newbest_unchanged": stats,
            "worse_candidates_seen_accepted": worse,
        }

    def route_plan(self, R: List[List[int]]) -> Dict[int, List[Tuple[str, int]]]:
        rids, req_of, is_pu = self.rids, self.req_of, self.is_pu
        return {
            self.vehs[vk].veh_id: [("PU" if is_pu[nd] else "DO", rids[req_of[nd]]) for nd in nodes]
            for vk, nodes in enumerate(R)
        }


def solve_hour_global(
    hour: int,
    requests: List[Dict[str, Any]],
    vehicles: List[Dict[str, Any]],
    *,
    seed_base: int,
    iterations: int,
    rejection_penalty: float,
    choice_miss_penalty: float,
    choice_excess_weight: float,
    near_deadline_buffer_min: float,
    od_pack=None,
    objective: Optional[Dict[str, Any]] = None,
    stop_time_min: float = 0.0,
) -> Dict[str, Any]:
    """Solve one hour over all its requests and vehicles.

    ``requests`` are the hour's in-area request dicts with
    ``choice_deadline_min`` filled; ``vehicles`` is the hour vehicle snapshot.
    ``iterations`` is the deterministic search budget.  ``od_pack`` (an
    ``od_pack.ODPack``) replaces the per-pair OD lookups of the hour matrix;
    the result is the same with or without it.  ``objective`` (from
    ``objective.load_objective``) makes this the v4 solver: the route cost uses
    its weights and is checked against ``objective.reference_cost``.  With
    ``stop_time_min`` a vehicle leaves a stop that long after its last pickup or
    drop-off there.  Returns
    ``{"route_plan": {veh_id: [("PU"|"DO", req_id), ...]}, "summary": {...}}``.
    """
    t_start = time.perf_counter()
    prob = HourProblem(
        requests,
        vehicles,
        rejection_penalty=rejection_penalty,
        choice_miss_penalty=choice_miss_penalty,
        choice_excess_weight=choice_excess_weight,
        near_deadline_buffer_min=near_deadline_buffer_min,
        od_pack=od_pack,
        objective=objective,
        stop_time_min=stop_time_min,
    )
    t_matrix = time.perf_counter()
    R, P, C, where, counts = prob.construct()
    t_construct = time.perf_counter()
    rng = random.Random(f"global_v3:{seed_base}:{hour}")  # SEED_FORMULA
    R, unassigned, stats = prob.search(R, P, C, where, iterations, rng)
    t_search = time.perf_counter()

    # Re-score the plan with the pipeline's own evaluator: its quality_score is
    # what the winner-only materialization check compares against.
    plan = prob.route_plan(R)
    official = A.materialize_route_plan(
        plan,
        requests,
        vehicles,
        events_path=None,
        speed_kmph=TR.SPEED_KMPH,
        rejection_penalty=rejection_penalty,
        alns_quality_profile=True,
        quality_choice_miss_penalty=choice_miss_penalty,
        quality_choice_excess_weight=choice_excess_weight,
        quality_near_deadline_buffer_min=near_deadline_buffer_min,
        stop_time_min=stop_time_min,
    )["summary"]
    score = official["quality_score"]
    objective_check = None
    if objective is None:
        search_cost = stats["route_cost"] + len(unassigned) * prob.unassigned_cost
        if abs(search_cost - official["search_best_cost"]) > 1e-6 * max(1.0, abs(search_cost)):
            raise RuntimeError(
                f"global_v3 cost differs from simulate_route at hour {hour}: "
                f"{search_cost} != {official['search_best_cost']}"
            )
    else:
        components = reference_components(plan, requests, vehicles, near_deadline_buffer_min, stop_time_min)
        reference = reference_cost(objective, components)
        if abs(stats["route_cost"] - reference) > 1e-6 * max(1.0, abs(reference)):
            raise RuntimeError(
                f"global_v4 cost differs from the reference evaluation at hour {hour}: "
                f"{stats['route_cost']} != {reference}"
            )
        objective_check = {"solver_cost": stats["route_cost"], "reference_cost": reference, **components}
    if score["not_choice_eligible"] != len(unassigned):
        raise RuntimeError(f"global_v3 served a request after its choice deadline at hour {hour}")

    return {
        "route_plan": plan,
        "summary": {
            "hour": hour,
            "candidates": prob.n,
            "served": prob.n - len(unassigned),
            "unassigned_req_ids": [prob.rids[rk] for rk in unassigned],
            "iterations": stats["iterations"],
            "iteration_budget": int(iterations),
            "best_found_at_iteration": stats["best_found_at_iteration"],
            "construct_iterations_or_counts": counts,
            "operator_calls_accepted_newbest_unchanged": stats["operator_calls_accepted_newbest_unchanged"],
            "worse_candidates_seen_accepted": stats["worse_candidates_seen_accepted"],
            "objective_check": objective_check,
            "matrix_sec": t_matrix - t_start,
            "construct_sec": t_construct - t_matrix,
            "search_sec": t_search - t_construct,
            "best_cost": official["best_cost"],
            "search_best_cost": official["search_best_cost"],
            "quality_score": score,
        },
    }
