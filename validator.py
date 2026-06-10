#!/usr/bin/env python3
"""
Schedule Validator

Validates the output of CuringScheduler against all modeling constraints
and computes KPI metrics. Can be run independently on a solution CSV
against a data folder.
"""

import argparse
import sys

import numpy as np
import pandas as pd


def validate_solution(solution: pd.DataFrame, loader) -> tuple:
    """
    Validate a solution DataFrame against loader data.

    Returns (all_passed, results_dict) where results_dict contains
    per-check results and computed KPIs.
    """
    sku_master = loader.sku_master
    machine_master = loader.machine_master
    machine_capability = loader.machine_capability
    mold_inventory = loader.mold_inventory
    demand = loader.demand

    planning_minutes = machine_master.available_hours.iloc[0] * 60
    capability_set = set(
        zip(machine_capability.machine_id, machine_capability.sku_id)
    )
    demand_dict = demand.set_index("sku_id").demand_qty.to_dict()
    machine_hours = machine_master.set_index("machine_id").available_hours.to_dict()
    sku_cycle = sku_master.set_index("sku_id").cycle_time_min.to_dict()
    sku_mold = sku_master.set_index("sku_id").mold_id.to_dict()
    mold_available = mold_inventory.set_index("mold_id").available_qty.to_dict()

    results = {}
    all_passed = True

    # ---- Feasibility Checks ----

    #1. Machine Capacity
    merged = solution.merge(
        sku_master[["sku_id", "cycle_time_min"]],
        left_on="sku", right_on="sku_id", how="left"
    )
    merged["used_minutes"] = merged["quantity"] * merged["cycle_time_min"]
    machine_violations = []
    for machine in machine_master.machine_id:
        used_minutes = merged[merged.machine == machine]["used_minutes"].sum()
        available_minutes = machine_hours[machine] * 60
        if used_minutes > available_minutes + 1e-6:
            machine_violations.append(
                f"  {machine}: used {used_minutes:.1f}min > available {available_minutes:.1f}min"
            )
    results["Machine Capacity"] = {"passed": len(machine_violations) == 0, "violations": machine_violations}
    if machine_violations:
        all_passed = False

    # 2. Demand Fulfillment
    fulfilled = solution.groupby("sku").quantity.sum()
    demand_violations = []
    for sku, demand_qty in demand_dict.items():
        actual = fulfilled.get(sku, 0)
        if actual < demand_qty - 1e-6:
            demand_violations.append(f"  {sku}: fulfilled {actual} < demand {demand_qty}")
    results["Demand Fulfillment"] = {"passed": len(demand_violations) == 0, "violations": demand_violations}
    if demand_violations:
        all_passed = False

    # 3. Mold Usage
    merged_mold = solution.merge(
        sku_master[["sku_id", "mold_id", "cycle_time_min"]],
        left_on="sku", right_on="sku_id", how="left"
    )
    merged_mold["used_minutes"] = merged_mold["quantity"] * merged_mold["cycle_time_min"]
    mold_used = merged_mold.groupby("mold_id")["used_minutes"].sum()
    mold_violations = []
    for mold_id, available_qty in mold_available.items():
        used_minutes = mold_used.get(mold_id, 0)
        capacity_minutes = available_qty * planning_minutes
        if used_minutes > capacity_minutes + 1e-6:
            mold_violations.append(
                f"  {mold_id}: used {used_minutes:.1f}min > capacity {capacity_minutes:.1f}min"
            )
    results["Mold Usage"] = {"passed": len(mold_violations) == 0, "violations": mold_violations}
    if mold_violations:
        all_passed = False

    # 4. Capability Guard
    capable_mask = solution.apply(
        lambda r: (r.machine, r.sku) in capability_set, axis=1
    )
    cap_violations = [
        f"  ({r.machine}, {r.sku}) not in capability set"
        for _, r in solution[~capable_mask].iterrows()
    ]
    results["Capability Guard"] = {"passed": len(cap_violations) == 0, "violations": cap_violations}
    if cap_violations:
        all_passed = False

    # 5. Non-Negativity
    neg_violations = [
        f"  {r.machine}/{r.sku}: qty={r.quantity}"
        for _, r in solution[solution.quantity < 0].iterrows()
    ]
    results["Non-Negativity"] = {"passed": len(neg_violations) == 0, "violations": neg_violations}
    if neg_violations:
        all_passed = False

    # ---- KPI Metrics ----

    # Per-machine utilization
    util = {}
    used_hours = {}
    for machine in machine_master.machine_id:
        used_minutes = merged[merged.machine == machine]["used_minutes"].sum()
        available_hours = machine_hours[machine]
        available_minutes = available_hours * 60
        util[machine] = used_minutes / available_minutes if available_minutes > 0 else 0
        used_hours[machine] = used_minutes / 60

    total_skus = len(demand_dict)
    filled = sum(1 for s, q in demand_dict.items() if fulfilled.get(s, 0) >= q - 1e-6)
    partial = sum(
        1 for s, q in demand_dict.items()
        if 0 < fulfilled.get(s, 0) < q - 1e-6
    )
    unmet = sum(1 for s, q in demand_dict.items() if fulfilled.get(s, 0) < 1e-6)

    # Mold utilization
    mold_util = {}
    for mold_id, available_qty in mold_available.items():
        used_minutes = mold_used.get(mold_id, 0)
        capacity_minutes = available_qty * planning_minutes
        mold_util[mold_id] = used_minutes / capacity_minutes if capacity_minutes > 0 else 0

    kpis = {
        "makespan_hours": max(used_hours.values()) if used_hours else 0,
        "avg_utilization": np.mean(list(util.values())) if util else 0,
        "load_std_dev": np.std(list(used_hours.values())) if used_hours else 0,
        "per_machine_util": util,
        "active_machines": sum(1 for v in util.values() if v > 0),
        "total_machines": len(util),
        "demand_fill_rate": filled / total_skus if total_skus > 0 else 0,
        "partial_demand_skus": partial,
        "unmet_demand_skus": unmet,
        "total_demand_skus": total_skus,
        "mold_utilization": mold_util,
        "total_assignments": len(solution),
    }
    results["kpis"] = kpis

    return all_passed, results


def print_report(results: dict) -> None:
    """Print a formatted validation report from results dict."""
    print("\n========== SCHEDULE VALIDATION REPORT ==========\n")
    print("--- Feasibility Checks ---")

    checks = [
        "Machine Capacity",
        "Demand Fulfillment",
        "Mold Usage",
        "Capability Guard",
        "Non-Negativity",
    ]

    for name in checks:
        res = results[name]
        status = "[PASS]" if res["passed"] else "[FAIL]"
        print(f"{status} {name}")
        for v in res["violations"][:5]:
            print(v)
        if len(res["violations"]) > 5:
            print(f"  ... and {len(res['violations']) - 5} more")

    kpis = results["kpis"]
    mold_util = kpis["mold_utilization"]
    avg_mold = np.mean(list(mold_util.values())) if mold_util else 0
    max_mold_id = max(mold_util, key=mold_util.get) if mold_util else "N/A"
    max_mold_val = mold_util[max_mold_id] if mold_util else 0

    print("\n--- KPI Metrics ---")
    print(f"Makespan          : {kpis['makespan_hours']:.2f} hours")
    print(f"Avg Utilization   : {kpis['avg_utilization']*100:.1f}%")
    print(f"Load Std Dev      : {kpis['load_std_dev']:.2f} hours")
    print(f"Demand Fill Rate  : {kpis['demand_fill_rate']*100:.1f}%")
    print(f"Partial Demand    : {kpis['partial_demand_skus']} SKUs")
    print(f"Unmet Demand      : {kpis['unmet_demand_skus']} SKUs")
    print(f"Total Assignments : {kpis['total_assignments']}")
    print(f"Active Machines   : {kpis['active_machines']}/{kpis['total_machines']}")
    print(f"Mold Utilization  : avg {avg_mold*100:.1f}%, max {max_mold_val*100:.1f}% ({max_mold_id})")

    print("\n--- Per-Machine Utilization ---")
    util = kpis["per_machine_util"]
    for machine in sorted(util.keys()):
        print(f"  {machine}: {util[machine]*100:.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate a scheduling solution against constraints and compute KPIs"
    )
    parser.add_argument(
        "--solution", "-s",
        required=True,
        help="Path to solution CSV file (machine, sku, quantity, hours)"
    )
    parser.add_argument(
        "--data-folder", "-d",
        required=True,
        help="Folder containing input CSV files"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress report output"
    )

    args = parser.parse_args()

    from scheduler import DataLoader

    loader = DataLoader(args.data_folder)
    try:
        loader.read_csvs()
    except FileNotFoundError as e:
        print(f"Error: Could not find data files in {args.data_folder}", file=sys.stderr)
        sys.exit(1)

    solution = pd.read_csv(args.solution)
    if solution.empty:
        print("Solution file is empty.")
        sys.exit(1)

    passed, results = validate_solution(solution, loader)

    if not args.quiet:
        print_report(results)

    if not passed:
        print("\nWARNING: Solution violates constraints!")
        sys.exit(1)

    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
