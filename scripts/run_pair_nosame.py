"""Experiment 2 of the decoder-side design (pair_fusion.py), WITHOUT the same-country flag.

Same 6 ICEWS05-15 runs as run_pair.py (on / shuffled, seeds 42-44, alternating), but the module sees
only the economic rows and the relation. Comparing the two experiments shows how much of the
module's effect came from the flag (country identity) rather than from the economic numbers.
Run names end in -decoder-nosame.

  python -X utf8 scripts/run_pair_nosame.py            # run what is not finished yet
  python -X utf8 scripts/run_pair_nosame.py --dry-run  # only list what would run

Skip / resume rules and the log file (runs/pair_queue_log.txt) are those of run_pair.py.
"""
from run_pair import pair_jobs, run_jobs

if __name__ == "__main__":
    run_jobs(pair_jobs(no_same=True), "pair-nosame", __doc__)
