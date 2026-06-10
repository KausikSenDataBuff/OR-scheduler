#!/usr/bin/env python3
"""
Synthetic Tyre Curing Data Generator

Generates synthetic manufacturing data for tyre curing schedule optimization:
- SKU master data
- Mold inventory
- Machine master and capabilities
- Demand forecasts
- Machine calendar availability
"""

import argparse
import os
import random

import numpy as np
import pandas as pd


def generate_sku_master(num_skus: int, num_molds: int, rng: np.random.Generator) -> pd.DataFrame:
    """Generate SKU master data with cycle times and mold assignments."""
    sku_master = pd.DataFrame({
        "sku_id": [f"S{i:03d}" for i in range(1, num_skus + 1)],
        "cycle_time_min": rng.integers(8, 20, num_skus)
    })
    sku_master["mold_id"] = rng.choice(
        [f"MO{i:02d}" for i in range(1, num_molds + 1)],
        num_skus
    )
    return sku_master


def generate_mold_inventory(num_molds: int, rng: np.random.Generator) -> pd.DataFrame:
    """Generate mold inventory with available quantities."""
    mold_inventory = pd.DataFrame({
        "mold_id": [f"MO{i:02d}" for i in range(1, num_molds + 1)],
        "available_qty": rng.integers(2, 8, num_molds)
    })
    return mold_inventory


def generate_machine_master(num_machines: int) -> pd.DataFrame:
    """Generate machine master data."""
    machine_master = pd.DataFrame({
        "machine_id": [f"M{i:02d}" for i in range(1, num_machines + 1)]
    })
    return machine_master


def generate_machine_capability(
    machine_master: pd.DataFrame,
    sku_master: pd.DataFrame,
    rng: random.Random
) -> pd.DataFrame:
    """Generate machine capability matrix (which SKUs each machine can produce)."""
    machine_capability = []
    for machine in machine_master.machine_id:
        max_capable = min(50, len(sku_master))
        min_capable = min(20, max_capable)
        sample_size = rng.randint(min_capable, max_capable) if min_capable <= max_capable else max_capable
        capable = rng.sample(list(sku_master.sku_id), sample_size)
        for sku in capable:
            machine_capability.append({
                "machine_id": machine,
                "sku_id": sku
            })
    return pd.DataFrame(machine_capability)


def generate_demand(sku_master: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Generate demand forecast per SKU."""
    demand = pd.DataFrame({
        "sku_id": sku_master.sku_id,
        "demand_qty": rng.integers(300, 2500, len(sku_master)),
        "priority": rng.integers(1, 5, len(sku_master))
    })
    return demand


def generate_machine_calendar(
    machine_master: pd.DataFrame,
    num_days: int,
    shifts_per_day: int,
    shift_hours: int
) -> pd.DataFrame:
    """Generate machine calendar with available hours."""
    machine_calendar = pd.DataFrame({
        "machine_id": machine_master.machine_id,
        "available_hours": num_days * shifts_per_day * shift_hours
    })
    return machine_calendar


def generate_all_data(
    num_skus: int = 100,
    num_machines: int = 60,
    num_molds: int = 40,
    num_days: int = 30,
    shifts_per_day: int = 3,
    shift_hours: int = 8,
    seed: int = 42
) -> dict:
    """Generate all synthetic data and return as a dictionary of DataFrames."""
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)

    sku_master = generate_sku_master(num_skus, num_molds, rng)
    mold_inventory = generate_mold_inventory(num_molds, rng)
    machine_master = generate_machine_master(num_machines)
    machine_capability = generate_machine_capability(machine_master, sku_master, py_rng)
    demand = generate_demand(sku_master, rng)
    machine_calendar = generate_machine_calendar(
        machine_master, num_days, shifts_per_day, shift_hours
    )

    return {
        "sku_master": sku_master,
        "mold_inventory": mold_inventory,
        "machine_master": machine_master,
        "machine_capability": machine_capability,
        "demand": demand,
        "machine_calendar": machine_calendar,
    }


def save_data(data: dict, output_dir: str) -> None:
    """Save all DataFrames as CSV files to the output directory."""
    os.makedirs(output_dir, exist_ok=True)

    file_mapping = {
        "sku_master": "sku_master.csv",
        "mold_inventory": "mold_inventory.csv",
        "machine_master": "machine_master.csv",
        "machine_capability": "machine_capability.csv",
        "demand": "demand.csv",
        "machine_calendar": "machine_calendar.csv",
    }

    for key, filename in file_mapping.items():
        data[key].to_csv(os.path.join(output_dir, filename), index=False)


def print_summary(data: dict) -> None:
    """Print a summary of generated data."""
    print("\n========== DATA SUMMARY ==========\n")
    print("SKUs :", len(data["sku_master"]))
    print("Machines :", len(data["machine_master"]))
    print("Molds :", len(data["mold_inventory"]))
    print("Capability rows :", len(data["machine_capability"]))
    print()
    print(data["sku_master"].head())
    print()
    print(data["mold_inventory"].head())
    print()
    print(data["machine_master"].head())
    print()
    print(data["machine_capability"].head())
    print()
    print(data["demand"].head())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic tyre curing schedule data"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="/tmp/scheduler_data",
        help="Output directory for CSV files (default: /tmp/scheduler_data)"
    )
    parser.add_argument(
        "--num-skus", type=int, default=100,
        help="Number of SKUs to generate (default: 100)"
    )
    parser.add_argument(
        "--num-machines", type=int, default=60,
        help="Number of machines to generate (default: 60)"
    )
    parser.add_argument(
        "--num-molds", type=int, default=40,
        help="Number of molds to generate (default: 40)"
    )
    parser.add_argument(
        "--num-days", type=int, default=30,
        help="Number of days in schedule horizon (default: 30)"
    )
    parser.add_argument(
        "--shifts-per-day", type=int, default=3,
        help="Shifts per day (default: 3)"
    )
    parser.add_argument(
        "--shift-hours", type=int, default=8,
        help="Hours per shift (default: 8)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--quiet", "-q", action="store_true",
        help="Suppress summary output"
    )

    args = parser.parse_args()

    data = generate_all_data(
        num_skus=args.num_skus,
        num_machines=args.num_machines,
        num_molds=args.num_molds,
        num_days=args.num_days,
        shifts_per_day=args.shifts_per_day,
        shift_hours=args.shift_hours,
        seed=args.seed
    )

    save_data(data, args.output_dir)
    print(f"\nCSV files generated successfully in {args.output_dir}")

    if not args.quiet:
        print_summary(data)


if __name__ == "__main__":
    main()
