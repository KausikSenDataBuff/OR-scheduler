#!/usr/bin/env python3
"""
Simple HTTP API server for the OR Scheduler.
Serves the frontend and exposes scheduler/validator endpoints.
"""

import json
import os
import subprocess
import sys
import threading
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse

SCHEDULER_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCHEDULER_DIR.parent))


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(SCHEDULER_DIR), **kwargs)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/run-scheduler":
            self._handle_run_scheduler()
        elif parsed.path == "/api/generate-data":
            self._handle_generate_data()
        else:
            self.send_error(404)

    def do_GET(self):
        if self.path == "/api/status":
            self._handle_status()
        else:
            super().do_GET()

    def _handle_generate_data(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            output_dir = body.get("output_dir", "/tmp/scheduler_data")
            num_skus = int(body.get("num_skus", 100))
            num_machines = int(body.get("num_machines", 60))
            num_molds = int(body.get("num_molds", 40))

            result = subprocess.run(
                [
                    sys.executable,
                    str(SCHEDULER_DIR.parent / "data_generator.py"),
                    "-o", output_dir,
                    "--num-skus", str(num_skus),
                    "--num-machines", str(num_machines),
                    "--num-molds", str(num_molds),
                    "-q",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )

            if result.returncode == 0:
                self._json_response({"ok": True, "output_dir": output_dir})
            else:
                self._json_response({"ok": False, "error": result.stderr}, status=500)
        except subprocess.TimeoutExpired:
            self._json_response({"ok": False, "error": "Timeout generating data"}, status=500)
        except Exception as e:
            self._json_response({"ok": False, "error": str(e)}, status=500)

    def _handle_run_scheduler(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            data_dir = body.get("data_dir", "/tmp/scheduler_data")
            output_dir = body.get("output_dir", "/tmp/scheduler_output")
            os.makedirs(output_dir, exist_ok=True)
            output_csv = os.path.join(output_dir, "solution.csv")

            result = subprocess.run(
                [
                    sys.executable,
                    str(SCHEDULER_DIR.parent / "scheduler.py"),
                    "-d", data_dir,
                    "-o", output_csv,
                ],
                capture_output=True,
                text=True,
                timeout=300,
            )

            # Parse solver status and makespan from output
            lines = result.stdout.split("\n")
            solver_status = ""
            makespan = ""
            for line in lines:
                if "Solver status:" in line:
                    solver_status = line.split("Solver status:")[1].strip()
                if "Makespan (hours):" in line:
                    makespan = line.split("Makespan (hours):")[1].strip()

            # Read solution for validation
            import pandas as pd
            from scheduler import DataLoader
            from validator import validate_solution

            solution = pd.read_csv(output_csv) if os.path.exists(output_csv) else pd.DataFrame()
            loader = DataLoader(data_dir)
            loader.read_csvs()
            passed, results = validate_solution(solution, loader)

            kpis = results.get("kpis", {})
            checks = {k: {"passed": v["passed"], "violations": v["violations"]}
 for k, v in results.items() if k != "kpis"}

            self._json_response({
                "ok": result.returncode == 0,
                "solver_status": solver_status,
                "makespan": makespan,
                "passed": passed,
                "checks": checks,
                "kpis": {
                    "makespan_hours": kpis.get("makespan_hours",0),
                    "avg_utilization": round(kpis.get("avg_utilization", 0) * 100, 1),
                    "load_std_dev": round(kpis.get("load_std_dev", 0), 2),
                    "demand_fill_rate": round(kpis.get("demand_fill_rate", 0) * 100, 1),
                    "partial_demand_skus": kpis.get("partial_demand_skus", 0),
                    "unmet_demand_skus": kpis.get("unmet_demand_skus", 0),
                    "total_assignments": kpis.get("total_assignments", 0),
                    "active_machines": kpis.get("active_machines", 0),
                    "total_machines": kpis.get("total_machines", 0),
                    "mold_utilization_avg": round(
                        sum(kpis.get("mold_utilization", {}).values()) /
                        max(len(kpis.get("mold_utilization", {})), 1) * 100, 1
                    ),
                    "per_machine_util": {
                        k: round(v * 100, 1) for k, v in kpis.get("per_machine_util", {}).items()
                    },
                },
                "output_csv": output_csv,
                "error": result.stderr if result.returncode != 0 else "",
            })
        except subprocess.TimeoutExpired:
            self._json_response({"ok": False, "error": "Timeout running scheduler"}, status=500)
        except Exception as e:
            self._json_response({"ok": False, "error": str(e)}, status=500)

    def _handle_status(self):
        self._json_response({"ok": True, "status": "running"})

    def _json_response(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", len(body))
        self.end_headers()
        self.wfile.write(body)


def run_server(port=8080):
    server = HTTPServer(("0.0.0.0", port), Handler)
    print(f"Serving at http://localhost:{port}")
    print(f"Open http://localhost:{port}/app.html in your browser")
    server.serve_forever()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    run_server(port)
