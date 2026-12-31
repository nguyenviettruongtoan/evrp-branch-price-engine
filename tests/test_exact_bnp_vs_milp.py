"""Ground-truth verification: Branch-and-Price vs independent DFS enumeration + HiGHS MILP."""

from __future__ import annotations

import numpy as np
import pytest

from evrp_bpc import CPP_AVAILABLE
from evrp_bpc.instance import generate_evrp_instance
from evrp_bpc.master import solve_branch_and_price
from evrp_bpc.milp_oracle import solve_exact_enumeration_milp
from evrp_bpc.physics import evaluate_route_deterministic


@pytest.mark.skipif(not CPP_AVAILABLE, reason="C++17 extension required")
@pytest.mark.parametrize(
    "topology,n_cust,b_cap,seed,wentges",
    [
        ("C", 6, 42.0, 2, 0.0),
        ("R", 7, 48.0, 4, 0.6),
        ("RC", 7, 36.0, 8, 0.6),
        ("R", 6, 38.0, 12, 0.7),
    ],
)
def test_bnp_exact_matches_independent_milp_zero_gap(
    topology: str, n_cust: int, b_cap: float, seed: int, wentges: float
):
    inst = generate_evrp_instance(
        n_cust=n_cust,
        n_stat=2,
        topology=topology,
        seed=seed,
        area_km=56.0,
        b_cap_kwh=b_cap,
        horizon_h=9.5,
    )
    milp_res = solve_exact_enumeration_milp(inst, linear_mode=False, max_routes=40000)
    assert milp_res["status"] == "optimal", f"MILP oracle status: {milp_res['status']}"

    bnp_res = solve_branch_and_price(
        inst,
        linear_mode=False,
        ng_size=4,  # force ng-tightening if cycles ever appear!
        wentges_alpha=wentges,
        bidirectional=True,
        use_feillet=True,
        max_nodes=80,
        max_cg_iter_root=180,
        max_cg_iter_node=80,
        time_limit_s=30.0,
    )
    assert bnp_res.status == "optimal", f"BnP did not finish optimal: {bnp_res.status} (gap={bnp_res.gap_pct}%)"
    assert abs(bnp_res.obj_ub - milp_res["obj"]) < 1e-4, (
        f"Gap vs MILP! BnP={bnp_res.obj_ub:.6f}, MILP={milp_res['obj']:.6f}"
    )
    assert bnp_res.gap_pct < 1e-3

    # Verify EVERY Lagrangian lower bound along the root CG trace is strictly valid (<= MILP optimum).
    for row in bnp_res.root_history:
        if np.isfinite(row["lag_lb"]):
            assert row["lag_lb"] <= milp_res["obj"] + 1e-4, (
                f"Invalid Lagrangian bound at iter {row['iter']}: {row['lag_lb']} > {milp_res['obj']}"
            )

    # Verify exact customer partitioning and deterministic route feasibility.
    visited = []
    tot_cost = 0.0
    for r, ct in zip(bnp_res.routes, bnp_res.charge_targets):
        ok, c = evaluate_route_deterministic(inst, r, ct, linear_mode=False)
        assert ok
        tot_cost += c
        visited.extend(n for n in r if 1 <= n <= inst.n_cust)
    assert sorted(visited) == list(range(1, inst.n_cust + 1))
    assert abs(tot_cost - bnp_res.obj_ub) < 1e-5
