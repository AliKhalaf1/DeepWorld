"""Consistency checks for the published entity-ranking comparisons."""
import csv
import statistics
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PaperResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / "reports/model_results.csv").open(encoding="utf-8", newline="") as f:
            cls.rows = list(csv.DictReader(f))

    def test_regeneration(self):
        subprocess.run([sys.executable, "-X", "utf8", "scripts/paper_results.py", "--check"],
                       cwd=ROOT, check=True, stdout=subprocess.PIPE)

    def test_raw_filtered_pairs(self):
        def key(row):
            return tuple(row[k] for k in ("experiment", "dataset", "protocol", "model", "seed"))

        raw = {key(r): r for r in self.rows if r["ranking"] == "raw"}
        for filtered in self.rows:
            if filtered["ranking"] == "filtered":
                original = raw[key(filtered)]
                self.assertEqual(original["alpha"], filtered["alpha"])
                for metric in ("mrr", "hits@1", "hits@3", "hits@10"):
                    self.assertLessEqual(float(original[metric]), float(filtered[metric]))

    def test_cutoff_baseline_matches_original_ablation(self):
        with (ROOT / "reports/icews0515_ablation.csv").open(encoding="utf-8", newline="") as f:
            reference = {r["seed"]: float(r["MRR"]) for r in csv.DictReader(f)
                         if r["method"] == "A" and r["history"] == "train"
                         and r["ranking"] == "raw" and r["subset"] == "all"}
        observed = {r["seed"]: float(r["mrr"]) for r in self.rows
                    if r["experiment"] == "cutoff" and r["model"] == "RE-GCN / Backbone"
                    and r["ranking"] == "raw" and r["protocol"] == "train"}
        self.assertEqual(set(observed), {"42", "43", "44"})
        for seed, score in observed.items():
            self.assertAlmostEqual(score, reference[seed], places=5)
        self.assertEqual(round(statistics.mean(observed.values()), 2), 36.82)
