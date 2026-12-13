import argparse
import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from fedclip.reproduce import commands
from fedclip.run import parser
from fedclip.table1 import report, KEYS


class TableTest(unittest.TestCase):
    def test_matrix(self):
        args = argparse.Namespace(output="out", device="cuda", workers=0, model_cache="cache",
                                  places_data="p", places_train_list="train", places_test_list="test",
                                  data="c", download=False, stage="all")
        recipe = json.loads(Path("experiments/table1.json").read_text())
        plan = [parser().parse_args(cmd[3:]) for cmd in commands(recipe, args)]
        self.assertEqual(Counter(x.action for x in plan), dict(prepare=2, train=10, evaluate=10, calibrate=10))
        self.assertTrue(all(x.table1 for x in plan))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for x in plan:
                if x.action != "evaluate":
                    continue
                folder = root / Path(x.output).name / x.method / "evaluation"
                folder.mkdir(parents=True)
                with (folder/"metrics.csv").open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["backbone", "deployment", *KEYS, "All_delta_pp", "Tail_delta_pp"])
                    for name in ["Unedited-GM", "G1-P", "Zero-Shot", "WiSE-FT", "LiNeS-0to1"]:
                        w.writerow([x.method, name, *([20]*5), 0, 0])
            report(root)
            with (root/"table1.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 26)
            self.assertEqual(rows[3]["deployment"], "LiNeS-0to1")
            self.assertEqual(rows[-1]["Tail_draft"], "42.35")
            self.assertEqual(sum(bool(r["Tail_delta_pp"]) for r in rows), 14)
