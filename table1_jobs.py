"""Launch validation or formal Table 1 jobs from the project root."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from fedclip.reproduce import commands
from fedclip.table1 import report

env = os.environ
python = sys.executable


def verify():
    files = [Path(env["CIFAR"])/"cifar-100-python"/f for f in ("train", "test", "meta")]
    files += [Path(env["PLACES"])/f"Places_LT_{s}.txt" for s in ("train", "test")]
    for path in files:
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    digest = hashlib.sha256()
    with (Path(env["MODEL"])/"ViT-B-16.pt").open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            digest.update(chunk)
    if digest.hexdigest() != "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f":
        raise ValueError("CLIP checksum mismatch")
    subprocess.run([python, "-m", "unittest", "discover", "-s", "tests"], check=True,
                   env=dict(env, CUDA_VISIBLE_DEVICES=""))
    print("ENV_PASS")


def build(recipe):
    places = Path(env["PLACES"])
    args = argparse.Namespace(data=env["CIFAR"], places_data=str(places),
        places_train_list=str(places/"Places_LT_train.txt"),
        places_test_list=str(places/"Places_LT_test.txt"), output=env["OUT"],
        model_cache=env["MODEL"], workers=2, device="cuda:0", download=False, stage="all")
    return commands(recipe, args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices="env plan cpu report check zero smoke round run".split())
    parser.add_argument("dataset", nargs="?", choices=["cifar", "places"])
    args = parser.parse_args()
    job = args.job
    recipe = json.loads(Path("experiments/table1.json").read_text())
    if args.dataset:
        recipe["datasets"] = ["cifar100" if args.dataset == "cifar" else "places"]
    root = Path(env["OUT"])
    if job == "plan":
        plan = build(recipe)
        for cmd in plan:
            print(*cmd)
        print(len(plan), "commands")
        return
    if job in ("env", "check", "cpu", "run"):
        verify()
    if job == "env":
        return
    if job in ("run", "report"):
        # Keep shared splits, zero-shot predictions and reports consistent.
        with (root/".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if job == "run":
                for cmd in build(recipe):
                    print(*cmd)
                    subprocess.run(cmd, check=True)
                if args.dataset:
                    print("DATASET_DONE", args.dataset)
                    return
            report(root)
            print("TABLE1_DONE", root/"table1.csv")
            return
    stages = {"check": ["one", "batch", "zero", "smoke", "round"],
              "cpu": ["one"]}.get(job, [job])
    for stage in stages:
        for dataset in recipe["datasets"]:
            for method in recipe["methods"] if stage == "smoke" else ["FedAvg"]:
                print("START", stage, dataset, method)
                subprocess.run([python, "preflight.py", stage, dataset, method,
                                "cpu" if job == "cpu" else "cuda:0"], check=True)
    print("CHECK_PASS", job, args.dataset or "both")


if __name__ == "__main__":
    main()
