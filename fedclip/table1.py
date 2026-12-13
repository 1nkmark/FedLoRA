"""Validate Table 1 inputs and compare measured percentages with the draft."""
import csv
import json
import math
import sys
from pathlib import Path


def check_split(dataset, split):
    counts = split["class_counts"]
    cifar = dataset == "cifar100"
    expected = (100, 10847, 100) if cifar else (365, 62500, 996)
    if min(counts) <= 0 or (len(counts), sum(counts), max(counts)/min(counts)) != expected:
        raise ValueError("Table 1 class count, size or imbalance mismatch")
    if not cifar and (sum(n > 100 for n in counts), sum(n <= 20 for n in counts)) != (131, 77):
        raise ValueError("Expected Places-LT Many/Medium/Few 131/157/77")
    order = sorted(range(len(counts)), key=lambda i: -counts[i])
    a, b = (30, 70) if cifar else (109, 255)
    if split["groups"] != dict(Head=order[:a], Middle=order[a:b], Tail=order[b:]):
        raise ValueError("Unexpected frequency groups")


# Published percentages in display order. Used only after evaluation.
REFERENCE = """68.36 68.97 66.93 69.67 27.32 39.17 37.91 37.64 42.45 22.56
72.69 88.87 74.02 54.73 26.92 38.90 56.12 34.67 27.45 19.60
75.93 84.50 74.70 69.00 31.84 44.11 51.52 41.18 40.64 21.00
71.81 85.63 72.98 56.43 26.73 40.73 55.66 36.90 31.02 19.97
77.57 86.37 75.13 72.03 34.55 44.50 51.87 41.66 40.96 20.87
72.56 87.67 72.38 57.70 27.88 37.52 53.85 32.71 27.71 19.87
75.82 84.93 73.60 69.67 32.40 42.72 47.21 40.29 41.50 21.00
72.66 89.00 73.65 55.00 26.88 38.94 56.14 34.68 27.55 19.60
77.67 86.40 75.13 72.33 34.73 44.47 52.21 41.49 40.77 20.79
75.55 78.10 72.58 76.97 33.71 39.11 34.68 40.68 41.40 18.84
76.34 80.17 73.78 75.93 33.70 42.68 39.39 42.08 46.75 19.63
75.21 85.20 73.78 67.13 31.37 42.16 53.70 37.95 36.30 20.63
75.80 83.03 73.30 71.90 33.33 42.81 46.60 40.32 42.35 21.50"""
KEYS = ("All", "Head", "Middle", "Tail", "Balancedness_percent")


def report(root):
    rows = []
    recipe = json.loads((Path(__file__).resolve().parents[1]/"experiments/table1.json").read_text())
    for i, dataset in enumerate(recipe["datasets"]):
        ref = iter(REFERENCE.splitlines())
        tag = "cifar100-if100" if i == 0 else "places-ifofficial"
        folder = root / (tag + "-dir0.5-data42-seed42-federated")
        for method in recipe["methods"]:
            with (folder/method/"evaluation/metrics.csv").open(encoding="utf-8-sig") as f:
                records = list(csv.DictReader(f))
            names = ["Unedited-GM", "G1-P"]
            if method == "FedAvg":
                names = ["Zero-Shot", "Unedited-GM", "WiSE-FT", "LiNeS-0to1", "G1-P"]
            for name in names:
                record, = [r for r in records if r["deployment"] == name and r["backbone"] == method]
                row = dict(dataset=dataset, trainer=method if name != "Zero-Shot" else "", deployment=name)
                target = next(ref).split()[5*i:]
                for key, baseline in zip(KEYS, target):
                    value = float(record[key])
                    if not 0 <= value <= 100:
                        raise ValueError(key)
                    row[key] = value
                    row[key+"_draft"] = baseline
                    row[key+"_error_pp"] = round(value - float(baseline), 8)
                if name not in ("Zero-Shot", "Unedited-GM"):
                    for key in ("All_delta_pp", "Tail_delta_pp"):
                        row[key] = float(record[key])
                        if not math.isfinite(row[key]):
                            raise ValueError(key)
                rows.append(row)
    with (root/"table1.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows written to {root/'table1.csv'}")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
