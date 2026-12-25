"""
moe_knapsack.py
===============
Global sensitivity-based mixed-precision MoE allocation solvers for OctaQuanta:
  1. `solve_expert_knapsack`: binary 2-bit vs 3-bit expert-level knapsack
     (compatible with both `octaquanta-llama.cpp` and `Strata-odce8`).
  2. `solve_projection_mckp`: Multiple-Choice Knapsack (exact lower-convex-hull
     Dyer-Zemel greedy upgrade) over the 4 native `.strata v1.1` per-expert
     configs: `(2b,2b)`, `(2b,3b)`, `(3b,2b)`, `(3b,3b)`.
"""

from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

CFG_NAMES = ("2b_2b", "2b_3b", "3b_2b", "3b_3b")


def solve_expert_knapsack(
    deltas_err: np.ndarray,
    delta_bytes: np.ndarray,
    byte_budget: int,
    layer_ids: Optional[np.ndarray] = None,
) -> dict:
    """Select binary expert upgrades (2-bit -> 3-bit) maximizing total error reduction
    within `byte_budget` extra bytes above all-2-bit.
    Uses exact 0-1 integer DP for non-uniform discrete costs when table size fits,
    and greedy density sort for uniform costs (already exact) or huge capacities.
    """
    de = np.asarray(deltas_err, dtype=np.float64).reshape(-1)
    db = np.asarray(delta_bytes, dtype=np.float64).reshape(-1)
    n = de.shape[0]
    assert db.shape[0] == n
    budget = int(byte_budget)

    use_3b = np.zeros(n, dtype=bool)
    pos_costs = [int(db[i]) for i in range(n) if de[i] > 0.0 and db[i] > 0]
    non_uniform = len(set(pos_costs)) > 1
    used = 0
    gain = 0.0

    used_dp = False
    if non_uniform and budget > 0:
        g = pos_costs[0]
        for c in pos_costs[1:]:
            g = math.gcd(g, c)
        g = max(1, g)
        cap = budget // g
        if n * cap <= 2_000_000:
            used_dp = True
            dp = np.zeros(cap + 1, dtype=np.float64)
            take = np.zeros((n, cap + 1), dtype=bool)
            for i in range(n):
                if de[i] <= 0.0:
                    continue
                ci = int(db[i]) // g
                if ci <= 0:
                    use_3b[i] = True
                    gain += float(de[i])
                    continue
                if ci > cap:
                    continue
                cand = dp[: cap + 1 - ci] + float(de[i])
                better = cand > dp[ci:] + 1e-15
                if np.any(better):
                    idx_w = np.nonzero(better)[0] + ci
                    dp[idx_w] = cand[better]
                    take[i, idx_w] = True
            w_cur = int(np.argmax(dp))
            gain += float(dp[w_cur])
            for i in range(n - 1, -1, -1):
                if take[i, w_cur]:
                    use_3b[i] = True
                    used += int(db[i])
                    w_cur -= int(db[i]) // g

    if not used_dp:
        ratio = np.where(db > 0, de / np.maximum(db, 1.0), 0.0)
        order = np.lexsort((np.arange(n), -ratio))
        for idx in order:
            if de[idx] <= 0.0:
                break
            cost = int(db[idx])
            if used + cost <= budget:
                use_3b[idx] = True
                used += cost
                gain += float(de[idx])

    per_layer: Dict[str, int] = {}
    if layer_ids is not None:
        lids = np.asarray(layer_ids).reshape(-1)
        for l_val in sorted(set(lids.tolist())):
            per_layer[str(int(l_val))] = int(use_3b[lids == l_val].sum())

    return {
        "use_3b": use_3b,
        "n_3b": int(use_3b.sum()),
        "n_2b": int((~use_3b).sum()),
        "used_extra_bytes": int(used),
        "total_error_reduction": float(gain),
        "per_layer_3b_counts": per_layer,
    }


def _lower_convex_hull(costs: np.ndarray, errs: np.ndarray) -> List[int]:
    """Compute strictly decreasing-slope lower convex hull indices sorted by ascending cost."""
    k = len(costs)
    # Sort by ascending cost, ascending error
    order = sorted(range(k), key=lambda j: (float(costs[j]), float(errs[j]), j))
    # Keep only the lowest-error option for any duplicate cost, and enforce strictly decreasing error
    filtered: List[int] = []
    best_e = float("inf")
    for idx in order:
        c = float(costs[idx])
        e = float(errs[idx])
        if filtered and c == float(costs[filtered[-1]]):
            continue
        if e < best_e:
            filtered.append(idx)
            best_e = e
    if len(filtered) <= 2:
        return filtered

    hull: List[int] = []
    for idx in filtered:
        while len(hull) >= 2:
            i0, i1 = hull[-2], hull[-1]
            c0, e0 = float(costs[i0]), float(errs[i0])
            c1, e1 = float(costs[i1]), float(errs[i1])
            c2, e2 = float(costs[idx]), float(errs[idx])
            # Gain per byte: (e0 - e1)/(c1 - c0) vs (e1 - e2)/(c2 - c1)
            # Pop i1 if second slope is >= first slope (non-convex / dominated)
            if (e1 - e2) * (c1 - c0) >= (e0 - e1) * (c2 - c1):
                hull.pop()
            else:
                break
        hull.append(idx)
    return hull


def solve_projection_mckp(
    costs_bytes: np.ndarray,
    errors: np.ndarray,
    total_byte_budget: int,
    layer_ids: Optional[np.ndarray] = None,
) -> dict:
    """Multiple-Choice Knapsack solver over K discrete precision choices per item.

    Args:
      costs_bytes: shape `[N, K]` total bytes per item per config.
      errors:      shape `[N, K]` distortion per item per config (lower is better).
      total_byte_budget: maximum total bytes across all N items.
    """
    costs = np.asarray(costs_bytes, dtype=np.float64)
    errs = np.asarray(errors, dtype=np.float64)
    assert costs.ndim == 2 and errs.shape == costs.shape
    n, k = costs.shape
    budget = int(total_byte_budget)

    # Use exact discrete MCKP DP when the scaled capacity table fits in RAM;
    # otherwise fall back to fast lower-convex-hull Dyer-Zemel greedy upgrade.
    min_cfgs = np.argmin(costs, axis=1)
    min_costs = np.array([int(costs[i, min_cfgs[i]]) for i in range(n)], dtype=np.int64)
    min_total = int(min_costs.sum())
    assert min_total <= budget, f"Minimum config cost {min_total} exceeds budget {budget}"
    rem_budget = budget - min_total
    dc_all = np.rint(costs).astype(np.int64) - min_costs[:, None]
    g = rem_budget
    for i in range(n):
        for c in range(k):
            dcv = int(dc_all[i, c])
            if dcv > 0:
                g = math.gcd(g, dcv)
    g = max(1, g)
    cap = rem_budget // g

    if cap >= 0 and n * cap <= 2_000_000:
        inf = float("inf")
        dp = np.full(cap + 1, inf, dtype=np.float64)
        dp[0] = 0.0
        choice = np.zeros((n, cap + 1), dtype=np.int32)
        for i in range(n):
            ndp = np.full(cap + 1, inf, dtype=np.float64)
            for c in range(k):
                wc = int(dc_all[i, c]) // g
                if wc < 0 or wc > cap:
                    continue
                cand = dp[: cap + 1 - wc] + float(errs[i, c])
                better = cand < ndp[wc:]
                if np.any(better):
                    idx_w = np.nonzero(better)[0] + wc
                    ndp[idx_w] = cand[better]
                    choice[i, idx_w] = c
            dp = ndp
        best_w = int(np.argmin(dp))
        chosen = np.zeros(n, dtype=np.int32)
        w_cur = best_w
        used = 0
        for i in range(n - 1, -1, -1):
            c_sel = int(choice[i, w_cur])
            chosen[i] = c_sel
            used += int(costs[i, c_sel])
            w_cur -= int(dc_all[i, c_sel]) // g
        total_err = float(sum(errs[i, chosen[i]] for i in range(n)))
    else:
        hulls: List[List[int]] = [_lower_convex_hull(costs[i], errs[i]) for i in range(n)]
        pos = [0] * n
        chosen = np.array([hulls[i][0] for i in range(n)], dtype=np.int32)
        used = int(sum(costs[i, chosen[i]] for i in range(n)))
        assert used <= budget, f"Minimum config cost {used} exceeds budget {budget}"

        # Max-heap via negated slope: (-gain_per_byte, item_idx, next_cfg_idx)
        heap: List[Tuple[float, int, int]] = []
        for i in range(n):
            if len(hulls[i]) > 1:
                c0, c1 = hulls[i][0], hulls[i][1]
                dc = float(costs[i, c1] - costs[i, c0])
                de = float(errs[i, c0] - errs[i, c1])
                if dc > 0.0 and de > 0.0:
                    heapq.heappush(heap, (-de / dc, i, 1))

        while heap:
            neg_slope, i, next_pos = heapq.heappop(heap)
            if next_pos != pos[i] + 1:
                continue
            cur_cfg = hulls[i][pos[i]]
            nxt_cfg = hulls[i][next_pos]
            dc = int(costs[i, nxt_cfg] - costs[i, cur_cfg])
            if used + dc <= budget:
                pos[i] = next_pos
                chosen[i] = nxt_cfg
                used += dc
                if next_pos + 1 < len(hulls[i]):
                    c_a = hulls[i][next_pos]
                    c_b = hulls[i][next_pos + 1]
                    dc2 = float(costs[i, c_b] - costs[i, c_a])
                    de2 = float(errs[i, c_a] - errs[i, c_b])
                    if dc2 > 0.0 and de2 > 0.0:
                        heapq.heappush(heap, (-de2 / dc2, i, next_pos + 1))

        total_err = float(sum(errs[i, chosen[i]] for i in range(n)))
    counts_global = {CFG_NAMES[c] if c < len(CFG_NAMES) else str(c): int((chosen == c).sum()) for c in range(k)}

    per_layer: Dict[str, Dict[str, int]] = {}
    if layer_ids is not None:
        lids = np.asarray(layer_ids).reshape(-1)
        for l_val in sorted(set(lids.tolist())):
            mask = lids == l_val
            per_layer[str(int(l_val))] = {
                CFG_NAMES[c] if c < len(CFG_NAMES) else str(c): int((chosen[mask] == c).sum())
                for c in range(k)
            }

    return {
        "chosen_cfg": chosen,
        "used_bytes": int(used),
        "total_error": total_err,
        "config_counts": counts_global,
        "per_layer_counts": per_layer,
    }
