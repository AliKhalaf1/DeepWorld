# DeepWorld

DeepWorld ranks missing participants in future political events. It combines a temporal RE-GCN backbone, optional country features, retrieval from earlier events and a probability mixture based on past answer counts.

## Economic decoder experiments

This branch tests actor-specific exposure, 12 months of economic history, bilateral trade, aid and shared commodity shocks on frozen ICEWS05-15 backbones. These comparisons disable historical memory and frequency fusion. See the [experiment and reproduction instructions](reports/exposure.md), [comparison tables](reports/exposure_tables.md), [per-seed results](reports/exposure.csv) and [earlier country ID plus economics control](reports/country_econ.md).

## Earlier memory study

- [Presentation with speaker notes](reports/DeepWorld.pptx)
- [Architecture, experiments and interpretation](reports/study.md)
- [Matched controls and hybrid results by seed](reports/controls.csv)
- [Earlier ablations with raw and filtered scores](reports/icews0515_ablation.csv)
- [Economic feature comparisons for ICEWS05-15](reports/tables_ICEWS05-15.md) and [ICEWS18](reports/tables_ICEWS18.md)

The economic hybrid averaged **41.33 filtered MRR** on ICEWS05-15, up 2.35 points from the same economic backbone. The static country-ID hybrid reached **41.48**. Both reuse historical events. These trials establish a benefit from historical memory on this split. They do not establish that time-varying economics beats country identity.

## Inspect the evidence

The committed metrics include 42, 43 and 44 as separate training seeds. JSON uses fractions. CSV and Markdown use percentages and report MRR changes in percentage points. Run these commands at the repository root. The first needs only the Python standard library.

```sh
python -X utf8 scripts/summarize_controls.py
python -X utf8 scripts/summarize.py --dataset ICEWS05-15
python -X utf8 -m unittest discover -s tests -v
```

The original economic runs use validation-based stopping. The memory study uses a fixed ten-epoch budget for each backbone. Keep these two groups separate. The initial local one-epoch pilot is preserved in [the memory report](reports/global_memory_results.md). Earlier results from Kaggle live under `kaggle_out/{slow,shuffled}/runs/`. Older incomplete local folders and the time-limited partial seed 43 are excluded from the reported means.

Each run has a JSON configuration or a copy embedded in its results. The new cloud results may contain paths under `/workspace`, `/root` or `/kaggle`. Use the local run directories below. The source column in the control CSV identifies the exact metric record for each row. A blank score indicates a metric the trial did not compute.

## Train from scratch

Use Python 3.12 with a CUDA build of PyTorch, NumPy, pandas and PyYAML. The training image used PyTorch 2.8 and CUDA 12.8. Tests also work on CPU. Install a PyTorch build compatible with your CUDA driver, then run `python -m pip install numpy pandas pyyaml`.

The processed country lookup and economic tables are included under `datasets/features/`. For training, supply the matching [RE-GCN benchmark](https://github.com/Lee-zix/RE-GCN) split under `datasets/ICEWS05-15/` or `datasets/ICEWS18/`. Each directory needs `entity2id.txt`, `relation2id.txt`, `train.txt`, `valid.txt` and `test.txt`. The reference runs built the entity-word graph from entity names. [Input hashes](reports/input_manifest.csv) identify the files used. Raw event data and saved model or optimizer weights stay outside Git.

To rebuild the economic tables from their sources, see [feature construction](reports/01_modifications.md). That route additionally needs the ICEWS dictionary files under `datasets/icews_dictionaries/` and an Excel reader for the WEO workbook. Revised source releases can change the values. Use a fresh checkout if rebuilding so the reference inputs stay available.

### A single paired experiment

The following PowerShell example uses a fresh output directory. Each of the three memory variants starts from the same selected economic backbone. The last two commands reproduce the mixture and the alternative history cutoff.

```powershell
python scripts/run_ablation.py on 42 --runs-dir rerun --seconds 7200
$base = "rerun/ablation_ICEWS05-15_his10_lr0.001_econ-on-slow+fast_seed42"
python scripts/run_controls.py slots64 42 --backbone $base --runs-dir rerun
python scripts/run_controls.py local 42 --backbone $base --runs-dir rerun
python scripts/run_controls.py global 42 --backbone $base --runs-dir rerun
python scripts/evaluate_hybrid.py $base
python scripts/evaluate_hybrid.py --train-only $base
```

### Full grid

Start in an empty output directory. Adjust `--seconds` for your GPU. Check for ten complete epochs per matched backbone and an early-stopping message or 40 epochs for fast-only runs. Runs with missing or partial epochs are unsuitable for the matched table.

```powershell
$dest = "reproduction"
foreach ($seed in 42,43,44) {
    foreach ($mode in "on","off","shuffled") {
        python scripts/run_ablation.py $mode $seed --seconds 7200 --runs-dir $dest
    }
    python scripts/run_controls.py fast $seed --seconds 14400 --runs-dir $dest
    python scripts/run_controls.py country $seed --seconds 7200 --runs-dir $dest
    $econ = "$dest/ablation_ICEWS05-15_his10_lr0.001_econ-on-slow+fast_seed$seed"
    $shuffle = "$dest/ablation_ICEWS05-15_his10_lr0.001_econ-shuffled-slow+fast_seed$seed"
    python scripts/run_controls.py shuffled $seed --backbone $shuffle --runs-dir $dest
    foreach ($trial in "slots64","local","global") {
        python scripts/run_controls.py $trial $seed --backbone $econ --runs-dir $dest
    }
    $paths = Get-ChildItem $dest -Directory | Where-Object Name -Match "^(control|ablation)_.*seed$seed$"
    foreach ($dir in $paths) {
        if ($dir.Name.StartsWith("ablation_")) {
            python scripts/evaluate_ablation.py $dir.FullName
        }
        python scripts/evaluate_hybrid.py $dir.FullName
        python scripts/evaluate_hybrid.py --train-only $dir.FullName
    }
}
python -X utf8 scripts/summarize_controls.py --runs $dest --out "$dest/controls.csv"
```

Use `--resume` with `run_controls.py fast` only when the corresponding `last.pt` exists in the same run directory. The resumed optimizer retains its moments. Dropout uses a fresh deterministic stream because the original checkpoint format omitted RNG state. The seed-43 run recorded here used this recovery after eleven epochs. An uninterrupted reproduction can differ slightly.
