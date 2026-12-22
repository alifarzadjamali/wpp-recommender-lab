"""End-to-end smoke test: offline comparison, then bundle build and a served request."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from service.app import create_app

ROOT = Path(__file__).resolve().parents[1]


class SmokeTest(unittest.TestCase):
    def run_module(self, *args):
        subprocess.run([sys.executable, *args], cwd=ROOT, check=True, capture_output=True)

    def test_demo_pipeline_and_service(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            self.run_module("run.py", "--source", "demo", "--epochs", "1",
                            "--output", str(out / "comparison"))
            report = pd.read_csv(out / "comparison" / "comparison.csv")
            self.assertEqual(set(report["model"]), {"v1_baseline", "v2_neural", "v3_hstu_style"})
            self.assertEqual(set(report["split"]), {"validation", "test"})
            run = json.loads((out / "comparison" / "run.json").read_text())
            self.assertEqual(run["source"], "demo")

            self.run_module("-m", "service.build", "--output", str(out / "service"))
            with TestClient(create_app(out / "service")) as client:
                self.assertEqual(client.get("/health").status_code, 200)
                self.assertEqual(len(client.get("/recommend/u3").json()["items"]), 10)


if __name__ == "__main__":
    unittest.main()
