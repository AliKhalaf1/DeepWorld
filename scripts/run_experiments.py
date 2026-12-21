"""Run the project's experiments one after another (the GPU fits one run at a time), then analyse each.

  python -X utf8 scripts/run_experiments.py            # run everything not finished yet
  python -X utf8 scripts/run_experiments.py --dry-run  # only list what would run

A run is skipped when runs/<its name>/results.json already exists, so the queue can be stopped and
restarted at any time. The order puts the main comparison first, so partial results are still usable.
Progress goes to runs/queue_log.txt.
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

I18, I0515 = "configs/icews18_baseline.yaml", "configs/icews0515_baseline.yaml"
SEEDS = (42, 43, 44)


def job(config, seed, econ="off", groups=None, where=None):
    name = "regcn" if econ == "off" else "deepworld"
    args = [config, "--seed", str(seed), "--name", name, "--econ", econ]
    if groups:
        args += ["--groups", groups]
    if where:
        args += ["--where", where]
    return args


JOBS = (
    # 1. main comparison on ICEWS18: plain RE-GCN vs RE-GCN + all indicators, 3 seeds
    [job(I18, s) for s in SEEDS] + [job(I18, s, "on") for s in SEEDS]
    # 2. main comparison on ICEWS05-15, first seed
    + [job(I0515, 42), job(I0515, 42, "on")]
    # 3. ICEWS18 ablations: slow only, fast only, and the shuffled-features control
    + [job(I18, s, "on", "slow") for s in SEEDS] + [job(I18, s, "on", "fast") for s in SEEDS]
    + [job(I18, s, "shuffled") for s in SEEDS]
    # 4. remaining ICEWS05-15 seeds
    + [j for s in (43, 44) for j in (job(I0515, s), job(I0515, s, "on"))]
    # 5. ICEWS05-15 shuffled-features control (does the gain there come from the economic content?)
    + [job(I0515, s, "shuffled") for s in SEEDS]
    # 6. ICEWS05-15 slow vs fast indicators (proposal §3.4; the dataset where econ helps)
    + [job(I0515, s, "on", "slow") for s in SEEDS] + [job(I0515, s, "on", "fast") for s in SEEDS]
    # 7. new design: pairwise decoder-side economic score (pair_fusion.py), each with its shuffled control
    + [job(c, s, econ, where="decoder") for c in (I18, I0515) for econ in ("on", "shuffled") for s in SEEDS]
)


def name_of(args):
    o = [f"seed={args[2]}", f"name={args[4]}", f'econ.mode="{args[6]}"']
    if "--groups" in args:
        o.append(f"econ.groups=[{args[args.index('--groups') + 1]}]")
    if "--where" in args:
        o.append(f"econ.where={args[args.index('--where') + 1]}")
    return run_name(load_config(ROOT / args[0], o))


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--dry-run", action="store_true")
opts = parser.parse_args()

log_path = ROOT / "runs" / "queue_log.txt"
log_path.parent.mkdir(exist_ok=True)


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    if not opts.dry_run:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


py = [sys.executable, "-X", "utf8"]
for i, args in enumerate(JOBS, 1):
    name = name_of(args)
    run_dir = ROOT / "runs" / name
    if (run_dir / "results.json").exists():
        log(f"[{i}/{len(JOBS)}] done already: {name}")
        if not (run_dir / "breakdown.json").exists() and not opts.dry_run:
            subprocess.run(py + ["scripts/analyze.py", str(run_dir)], cwd=ROOT)
        continue
    if opts.dry_run:
        log(f"[{i}/{len(JOBS)}] would run: {name}")
        continue
    if run_dir.exists():  # an unfinished earlier attempt: keep it aside, never overwrite
        run_dir.rename(run_dir.with_name(f"{name}_incomplete_{time.strftime('%Y%m%d%H%M%S')}"))
    log(f"[{i}/{len(JOBS)}] start: {name}")
    t0 = time.time()
    with open(ROOT / "runs" / f"{name}.stdout.txt", "w", encoding="utf-8") as out:
        code = subprocess.run(py + ["scripts/train.py"] + args, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT).returncode
    if code != 0 or not (run_dir / "results.json").exists():
        log(f"[{i}/{len(JOBS)}] FAILED (exit {code}): {name}; see runs/{name}.stdout.txt")
        continue
    (ROOT / "runs" / f"{name}.stdout.txt").replace(run_dir / "stdout.txt")
    subprocess.run(py + ["scripts/analyze.py", str(run_dir)], cwd=ROOT)
    log(f"[{i}/{len(JOBS)}] finished in {(time.time() - t0) / 60:.1f} min: {name}")
log("queue complete")
