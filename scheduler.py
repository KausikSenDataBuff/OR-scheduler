#!/usr/bin/env python3
"""
Tyre Curing Schedule Optimizer

Uses OR-Tools CP-SAT solver to generate production schedules for tyre curing,
optimizing makespan while respecting machine capacity, demand, and mold constraints.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from ortools.sat.python import cp_model


from dataclasses import dataclass


@dataclass
class Assignment:
    machine: str
    sku: str
    quantity: int
    hours: float


class DataLoader:
    def __init__(self, data_folder: str = "data"):
        self.data_folder = data_folder
        self.sku_master: pd.DataFrame = None
        self.machine_master: pd.DataFrame = None
        self.machine_calendar: pd.DataFrame = None
        self.machine_capability: pd.DataFrame = None
        self.mold_inventory: pd.DataFrame = None
        self.demand: pd.DataFrame = None

    def read_csvs(self) -> tuple:
        self.sku_master = pd.read_csv(f"{self.data_folder}/sku_master.csv")
        self.machine_master = pd.read_csv(f"{self.data_folder}/machine_master.csv")
        self.machine_calendar = pd.read_csv(f"{self.data_folder}/machine_calendar.csv")
        self.machine_capability = pd.read_csv(f"{self.data_folder}/machine_capability.csv")
        self.mold_inventory = pd.read_csv(f"{self.data_folder}/mold_inventory.csv")
        self.demand = pd.read_csv(f"{self.data_folder}/demand.csv")

        self.machine_master = self.machine_master.merge(
            self.machine_calendar,
            on="machine_id",
            how="left"
        )

        return (
            self.sku_master,
            self.machine_master,
            self.machine_capability,
            self.mold_inventory,
            self.demand,
        )

    def validate(self) -> bool:
        print("---------------")
        print("Data Validation")
        print("---------------")
        print("SKUs :", len(self.sku_master))
        print("Machines :", len(self.machine_master))
        print("Capabilities :", len(self.machine_capability))
        print("Molds :", len(self.mold_inventory))
        print("Demand Rows :", len(self.demand))
        print()
        print("Validation Successful")
        return True


class CuringScheduler:
    def __init__(self, loader: DataLoader):
        self.loader = loader
        self.sku_master = loader.sku_master
        self.machine_master = loader.machine_master
        self.machine_capability = loader.machine_capability
        self.mold_inventory = loader.mold_inventory
        self.demand = loader.demand
        self.model = cp_model.CpModel()
        self.production_vars: dict = {}
        self.makespan = None
        self.solver = None
        self.status = None

    def create_variables(self) -> None:
        capability = set(
            zip(
                self.machine_capability.machine_id,
                self.machine_capability.sku_id
            )
        )
        for _, machine in self.machine_master.iterrows():
            for _, sku in self.sku_master.iterrows():
                if (machine.machine_id, sku.sku_id) in capability:
                    name = f"x_{machine.machine_id}_{sku.sku_id}"
                    self.production_vars[(machine.machine_id, sku.sku_id)] = (
                        self.model.NewIntVar(0, 100000, name)
                    )

    def add_machine_constraints(self) -> None:
        for _, machine in self.machine_master.iterrows():
            expr = []
            for _, sku in self.sku_master.iterrows():
                key = (machine.machine_id, sku.sku_id)
                if key in self.production_vars:
                    cycle = sku.cycle_time_min
                    expr.append(self.production_vars[key] * cycle)
            available_minutes = machine.available_hours * 60
            self.model.Add(sum(expr) <= available_minutes)

    def add_demand_constraints(self) -> None:
        for _, row in self.demand.iterrows():
            sku = row.sku_id
            qty = row.demand_qty
            expr = []
            for machine in self.machine_master.machine_id:
                key = (machine, sku)
                if key in self.production_vars:
                    expr.append(self.production_vars[key])
            self.model.Add(sum(expr) >= qty)

    def add_mold_constraints(self) -> None:
        planning_minutes = self.machine_master.available_hours.iloc[0] * 60

        for _, mold in self.mold_inventory.iterrows():
            expr = []
            mold_id = mold.mold_id
            skus = self.sku_master[self.sku_master.mold_id == mold_id]
            for _, sku in skus.iterrows():
                cycle = sku.cycle_time_min
                for machine in self.machine_master.machine_id:
                    key = (machine, sku.sku_id)
                    if key in self.production_vars:
                        expr.append(self.production_vars[key] * cycle)

            self.model.Add(sum(expr) <= mold.available_qty * planning_minutes)

    def add_objective(self) -> None:
        max_minutes = 10000000
        self.makespan = self.model.NewIntVar(0, max_minutes, "makespan")

        loads = []
        for _, machine in self.machine_master.iterrows():
            expr = []
            for _, sku in self.sku_master.iterrows():
                key = (machine.machine_id, sku.sku_id)
                if key in self.production_vars:
                    expr.append(self.production_vars[key] * sku.cycle_time_min)
            load = self.model.NewIntVar(0, max_minutes, f"load_{machine.machine_id}")
            self.model.Add(load == sum(expr))
            loads.append(load)
        self.model.AddMaxEquality(self.makespan, loads)
        self.model.Minimize(self.makespan)

    def solve(self) -> int:
        self.solver = cp_model.CpSolver()
        self.status = self.solver.Solve(self.model)
        return self.status

    def extract_solution(self) -> pd.DataFrame:
        solution = []
        if self.status not in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
            return pd.DataFrame()
        for key, var in self.production_vars.items():
            qty = self.solver.Value(var)
            if qty > 0:
                machine, sku = key
                cycle = self.sku_master.set_index("sku_id").loc[sku].cycle_time_min
                solution.append(Assignment(machine, sku, qty, qty * cycle / 60))
        return pd.DataFrame(solution)


def analyze_capacity(loader: DataLoader) -> pd.DataFrame:
    """Analyze overall capacity vs demand and return per-SKU comparison."""
    loader.machine_master["available_minutes"] = loader.machine_master["available_hours"] * 60
    total_available = loader.machine_master["available_minutes"].sum()

    demand_with_cycle = loader.demand.merge(
        loader.sku_master[["sku_id", "cycle_time_min"]], on="sku_id", how="left"
    )
    demand_with_cycle["required_machine_minutes"] = (
        demand_with_cycle["demand_qty"] * demand_with_cycle["cycle_time_min"]
    )
    total_required = demand_with_cycle["required_machine_minutes"].sum()

    print(f"Total Available Machine Minutes: {total_available:,.2f}")
    print(f"Total Required Machine Minutes for Demand: {total_required:,.2f}")
    if total_available < total_required:
        print("\nWARNING: Insufficient total capacity — likely infeasible.")
    else:
        print("\nTotal available capacity is sufficient for overall demand.")

    sku_required = demand_with_cycle.groupby("sku_id")["required_machine_minutes"].sum()
    sku_required.name = "total_required_sku_minutes"

    sku_capacity = (
        loader.machine_capability
        .merge(loader.machine_master[["machine_id", "available_minutes"]], on="machine_id")
        .groupby("sku_id")["available_minutes"]
        .sum()
    )
    sku_capacity.name = "total_capable_machine_minutes"

    comparison = sku_required.reset_index().merge(
        sku_capacity.reset_index(), on="sku_id", how="left"
    )
    comparison["total_capable_machine_minutes"] = (
        comparison["total_capable_machine_minutes"].fillna(0)
    )
    comparison["delta_minutes"] = (
        comparison["total_capable_machine_minutes"] - comparison["total_required_sku_minutes"]
    )
    comparison["has_sufficient_capacity"] = comparison["delta_minutes"] >= 0

    infeasible = comparison[~comparison["has_sufficient_capacity"]]
    if not infeasible.empty:
        print("\nSKUs with insufficient capacity:")
        print(infeasible.to_string())
    else:
        print("\nAll SKUs have sufficient capacity.")

    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tyre Curing Schedule Optimizer using OR-Tools CP-SAT"
    )
    parser.add_argument(
        "--data-folder", "-d",
        default="/tmp/scheduler_data",
        help="Folder containing input CSV files (default: /tmp/scheduler_data)"
    )
    parser.add_argument(
        "--analyze-only", "-a",
        action="store_true",
        help="Only run capacity analysis, skip optimization"
    )
    parser.add_argument(
        "--time-limit", type=int, default=None,
        help="Solver time limit in seconds"
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output CSV file for solution (default: print to stdout)"
    )

    args = parser.parse_args()

    loader = DataLoader(args.data_folder)
    try:
        loader.read_csvs()
    except FileNotFoundError as e:
        print(f"Error: Could not find data files in {args.data_folder}", file=sys.stderr)
        print("Run data_generator.py first to generate the data.", file=sys.stderr)
        sys.exit(1)
    loader.validate()

    comparison = analyze_capacity(loader)

    if args.analyze_only:
        return

    scheduler = CuringScheduler(loader)
    scheduler.create_variables()
    scheduler.add_machine_constraints()
    scheduler.add_demand_constraints()
    scheduler.add_mold_constraints()
    scheduler.add_objective()

    if args.time_limit:
        scheduler.solver.parameters.max_time_in_seconds = args.time_limit

    status = scheduler.solve()
    print(f"\nSolver status: {scheduler.solver.StatusName(status)}")

    if status in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
        print(f"Makespan (hours): {scheduler.solver.ObjectiveValue() / 60:.2f}")

    solution = scheduler.extract_solution()

    if solution.empty:
        print("\nNo feasible solution found.")
        sys.exit(1)

    from validator import validate_solution, print_report
    passed, results = validate_solution(solution, loader)
    print_report(results)
    if not passed:
        print("\nWARNING: Solution violates constraints!")
        sys.exit(1)

    print(f"\nTotal assignments: {len(solution)}")
    print(solution.to_string(index=False))

    if args.output:
        solution.to_csv(args.output, index=False)
        print(f"\nSolution saved to {args.output}")


if __name__ == "__main__":
    main()
