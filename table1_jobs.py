"""Launch validation or formal Table 1 jobs from the project root."""
import argparse
from contextlib import ExitStack, contextmanager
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


@contextmanager
def dataset_locks(root, datasets):
    """Share the legacy lock to exclude older runners, then lock each dataset."""
    with ExitStack() as stack:
        files = [(".lock", fcntl.LOCK_SH)]
        files.extend((f".{ds}.lock", fcntl.LOCK_EX) for ds in sorted(set(datasets)))
        descriptors = []
        for name, mode in files:
            handle = stack.enter_context((root/name).open("a"))
            try:
                fcntl.flock(handle, mode | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f"Table 1 busy ({name}). Wait for the active job to finish.") from None
            descriptors.append(handle.fileno())
        yield tuple(descriptors)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices="env plan cpu report check zero smoke round run".split())
    parser.add_argument("dataset", nargs="?", choices=["cifar", "places"])
    args = parser.parse_args()
    job = args.job
    recipe = json.loads(Path("experiments/table1.json").read_text())
    if job == "report" and args.dataset:
        parser.error("report requires both datasets")
    if args.dataset:
        recipe["datasets"] = ["cifar100" if args.dataset == "cifar" else "places"]
    root = Path(env["OUT"])
    if job == "plan":
        plan = build(recipe)
        for cmd in plan:
            print(*cmd)
        print(len(plan), "commands")
        return
    if job in ("env", "check", "cpu"):
        verify()
    if job == "env":
        return
    if job in ("run", "report"):
        with dataset_locks(root, recipe["datasets"]) as locks:
            if job == "run":
                verify()
                for cmd in build(recipe):
                    print(*cmd)
                    # Keep the locks if the launcher exits while a child is writing.
                    subprocess.run(cmd, check=True, pass_fds=locks)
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
