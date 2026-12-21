"""Experiment 1 of the decoder-side design (pair_fusion.py), WITH the same-country flag.

ICEWS05-15, 6 runs one after another, alternating so each real run is soon followed by its control:
  on 42, shuffled 42, on 43, shuffled 43, on 44, shuffled 44

  python -X utf8 scripts/run_pair.py            # run what is not finished yet
  python -X utf8 scripts/run_pair.py --dry-run  # only list what would run

Unlike run_experiments.py, this touches only its own 6 run folders:
  - results.json exists          -> skipped (analyze.py is run if breakdown.json is missing)
  - folder with last.pt, no results -> RESUMED from the last saved epoch (so a stopped run can continue)
  - folder without last.pt       -> moved aside as <name>_incomplete_<time>, then started fresh
Progress goes to runs/pair_queue_log.txt. The same-country-flag-free version is run_pair_nosame.py.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deepworld.config import load_config  # noqa: E402
from deepworld.train import run_name  # noqa: E402

CONFIG = "configs/icews0515_baseline.yaml"
SEEDS = (42, 43, 44)


def pair_jobs(no_same=False):
    """(seed, econ mode) pairs in alternating order, as train.py argument lists."""
    jobs = []
    for seed in SEEDS:
        for econ in ("on", "shuffled"):
            args = [CONFIG, "--seed", str(seed), "--name", "deepworld", "--econ", econ, "--where", "decoder"]
            jobs.append(args + (["--no-same"] if no_same else []))
    return jobs


def name_of(args):
    overrides = [f"seed={args[2]}", f"name={args[4]}", f'econ.mode="{args[6]}"', f"econ.where={args[8]}"]
    if "--no-same" in args:
        overrides.append("econ.pair_same=false")
    return run_name(load_config(ROOT / args[0], overrides))


def run_jobs(jobs, title, doc=__doc__):
    parser = argparse.ArgumentParser(description=doc,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    dry_run = parser.parse_args().dry_run
    log_path = ROOT / "runs" / "pair_queue_log.txt"

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  [{title}] {msg}"
        print(line, flush=True)
        if not dry_run:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    py = [sys.executable, "-X", "utf8"]
    n = len(jobs)
    for i, args in enumerate(jobs, 1):
        name = name_of(args)
        run_dir = ROOT / "runs" / name
        if (run_dir / "results.json").exists():
            log(f"[{i}/{n}] done already: {name}")
            if not (run_dir / "breakdown.json").exists() and not dry_run:
                subprocess.run(py + ["scripts/analyze.py", str(run_dir)], cwd=ROOT)
            continue
        resume = (run_dir / "last.pt").exists()
        if dry_run:
            log(f"[{i}/{n}] would {'resume' if resume else 'run'}: {name}")
            continue
        if run_dir.exists() and not resume:  # started but never saved an epoch: keep it aside, never overwrite
            run_dir.rename(run_dir.with_name(f"{name}_incomplete_{time.strftime('%Y%m%d%H%M%S')}"))
        log(f"[{i}/{n}] {'resume' if resume else 'start'}: {name}")
        t0 = time.time()
        stdout = ROOT / "runs" / f"{name}.stdout.txt"
        with open(stdout, "a", encoding="utf-8") as out:
            code = subprocess.run(py + ["scripts/train.py"] + args + ["--set", "train.resume=true"],
                                  cwd=ROOT, stdout=out, stderr=subprocess.STDOUT).returncode
        if code != 0 or not (run_dir / "results.json").exists():
            log(f"[{i}/{n}] FAILED (exit {code}): {name}; see runs/{name}.stdout.txt")
            continue
        stdout.replace(run_dir / "stdout.txt")
        subprocess.run(py + ["scripts/analyze.py", str(run_dir)], cwd=ROOT)
        log(f"[{i}/{n}] finished in {(time.time() - t0) / 60:.1f} min: {name}")
    log("all done")


if __name__ == "__main__":
    run_jobs(pair_jobs(no_same=False), "pair")
