# Reproducing the training runs

Use Python 3.12 with a CUDA build of PyTorch, NumPy, pandas and PyYAML. The training image used PyTorch 2.8 and CUDA 12.8. Tests also work on CPU. Install a PyTorch build compatible with your CUDA driver, then run `python -m pip install numpy pandas pyyaml`.

The processed country lookup and economic tables are included under `datasets/features/`. For training, supply the matching [RE-GCN benchmark](https://github.com/Lee-zix/RE-GCN) split under `datasets/ICEWS05-15/` or `datasets/ICEWS18/`. Each directory needs `entity2id.txt`, `relation2id.txt`, `train.txt`, `valid.txt` and `test.txt`. The reference runs built the entity-word graph from entity names. [Input hashes](input_manifest.csv) identify the files used. Raw event data and saved model or optimizer weights stay outside Git.

To rebuild the economic tables from their sources, see [feature construction](01_modifications.md). That route additionally needs the ICEWS dictionary files under `datasets/icews_dictionaries/` and an Excel reader for the WEO workbook. Revised source releases can change the values. Use a fresh checkout if rebuilding so the reference inputs stay available.

### A single paired experiment

The following PowerShell example uses a fresh output directory. Each of the three memory variants starts from the same selected economic backbone. The evaluation commands score the selected mixture, the alternative history cutoff and the fixed-weight control.

```powershell
python scripts/run_ablation.py on 42 --runs-dir rerun --seconds 7200
$base = "rerun/ablation_ICEWS05-15_his10_lr0.001_econ-on-slow+fast_seed42"
python scripts/run_controls.py slots64 42 --backbone $base --runs-dir rerun
python scripts/run_controls.py local 42 --backbone $base --runs-dir rerun
python scripts/run_controls.py global 42 --backbone $base --runs-dir rerun
python scripts/evaluate_hybrid.py $base
python scripts/evaluate_hybrid.py --train-only $base
python scripts/evaluate_hybrid.py --fixed-raw $base
```

### Matched memory experiments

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
        python scripts/evaluate_hybrid.py --fixed-raw $dir.FullName
    }
}
python -X utf8 scripts/summarize_controls.py --runs $dest --out "$dest/controls.csv"
```

Use `--resume` with `run_controls.py fast` only when the corresponding `last.pt` exists in the same run directory. The resumed optimizer retains its moments. Dropout uses a fresh deterministic stream because the original checkpoint format omitted RNG state. The seed-43 run recorded here used this recovery after eleven epochs. An uninterrupted reproduction can differ slightly.

## Other experiments

- For the original economic feature study, see [feature preparation and the training commands](01_modifications.md) and [evaluation](02_results.md).
- For the joint country and indicator control, see [country fusion](country_econ.md).
- Follow [economic decoder training](exposure.md) for the frozen-backbone experiments. After training, use the following command to score raw ranks from those same checkpoints.

```powershell
python -X utf8 scripts/analyze_exposure.py --backbones rerun --runs rerun/exposure --raw --out rerun/reports/exposure_raw.csv
```

## Rebuilding the paper tables

Run `python -X utf8 scripts/paper_results.py` from the repository root to refresh the [README](../README.md), [LaTeX](paper_tables.tex) and [per-seed CSV](model_results.csv) from the reference records. This script reads the original run names under `runs/` and `kaggle_out/`. It leaves new experiments in separate output directories alone. Use `--check` to verify the files without changing them.

The per-seed CSV uses scores multiplied by 100. Its `source` column identifies the exact file, with `reports/exposure_raw.csv` storing the raw replay as fractions. For those rows, the [decoder names](../scripts/summarize_exposure.py) map the labels to the variant IDs in the replay. In each `runs/exposure/<variant>_seed<seed>/results.json`, the backbone checksum identifies the graph checkpoint. Model inputs and weights are only required for training and replay.
