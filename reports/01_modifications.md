# Report 1: What we changed compared to the original RE-GCN

DeepWorld: forecasting world events with temporal graph neural networks and economic indicators.
Ali Khalaf, Hazem Montasser.

The original model is RE-GCN (Li et al., SIGIR 2021, "Temporal Knowledge Graph Reasoning Based on
Evolutional Representation Learning"), from its official repository (`Lee-zix/RE-GCN`). This report
explains, step by step, everything we changed or added, and how we checked that the changes are correct.

Words used below:

- **Event / quadruple**: one row `(subject, relation, object, day)`, for example
  `(Donald Trump, Make statement, Kim Jong-Un, 2018-06-12)`.
- **Query**: an event with the object hidden, `(subject, relation, ?, day)`. The model ranks all
  entities; the rank of the true object gives the scores.
- **MRR / Hits@k**: mean of 1/rank, and share of queries whose answer is in the top k.
  - **Raw**: counts every other entity ranked above the answer.
  - **Time-aware filtered**: ignores entities that are also true answers on that same day.
- **Entity embedding**: the vector the model learns for each entity.
- **Leakage**: giving the model information it could not have had on the prediction day.

---

## Part A. Changes to the original code (folder `RE-GCN/`)

We needed the original code to run unchanged in behaviour on our machine (Windows 11, RTX 4060 Ti 8 GB),
so we could reproduce the paper's baseline. The original needs PyTorch 1.6 and DGL 0.5.2.
- Neither supports this GPU (CUDA 12 architecture).
- DGL (the "Deep Graph Library" graph package) no longer ships builds for these versions on Windows.

| File | Change | Why |
|---|---|---|
| `rgcn/simple_graph.py` (new) | A small replacement for the few DGL graph features RE-GCN uses: node/edge data, in-degrees, `apply_edges`, `update_all` (message passing with sum), `.to(device)`. Written in plain PyTorch with `index_add_`. | DGL cannot be installed for our GPU. |
| `rgcn/layers.py` | `import dgl.function as fn` → `from rgcn.simple_graph import fn` | Uses the replacement. |
| `rgcn/utils.py` | `build_sub_graph` builds a `SimpleGraph` instead of a `DGLGraph`. | Uses the replacement. |
| `rgcn/knowledge_graph.py` | The unused DGL download helpers are replaced by stubs. | The import failed without DGL. |
| `src/main.py` | Removed `import dgl`. Checkpoint file name no longer contains `:` and `\|` (invalid on Windows) and now includes learning rate and seed. Added `--seed` (seeds Python, NumPy and PyTorch) and `--tag`. Settings saved beside each checkpoint as `.settings.json`. | Windows file names; reproducible runs; one record per experiment. |
| `data/ICEWS18/e-w-graph.txt`, `word2id.txt` | Generated with the repository's own `ent2word.py`. | Needed by the static graph and not shipped for ICEWS18. |

Nothing in the model, the loss, the training loop or the evaluation of the original was changed.
On Windows, Python must be started with `-X utf8`, because the data files are UTF-8.

**Reproduction check (original code, ICEWS18, seed 42, history 3):**

| Setting | Measure | Ours (raw) MRR / H@1 / H@3 / H@10 | Paper (raw) |
|---|---|---|---|
| multi-step (paper's main table) | raw | 27.74 / 17.88 / 31.56 / 47.03 | 27.51 / 17.82 / 31.17 / 46.55 |
| single-step ("w. GT" in the paper) | raw | 30.93 / 20.32 / 35.12 / 51.87 | 30.55 / 20.00 / 34.73 / 51.46 |

The baseline reproduces the paper, slightly above it.
- **Multi-step:** the history stays fixed at the last known days for the whole test period. This is what you get in real forecasting.
- **Single-step:** each test day is predicted with the true events of the days before it.

---

## Part B. The new, cleaner code base (folder `deepworld/`)

We rewrote the model in a smaller, readable package so the economic features could be added cleanly.

```
deepworld/
  configs/         settings files (YAML) and the indicator catalogue
  datasets/        copies of the event data + dictionaries + economic data (raw and built tables)
  deepworld/
    data/          reading the event files, building one graph per day
    models/        RE-GCN layers, decoders, the model, and the economic fusion module
    features/      entity → country lookup, building the leakage-safe economic table
    evaluate.py    ranking, raw and time-aware filtered metrics
    train.py       training loop, best-epoch selection, testing
    analysis.py    breakdown by event type and country income group
  scripts/         command-line entry points
  runs/            one folder per experiment (log, settings, checkpoint, results)
  reports/         these reports
```

### B1. What stayed the same as RE-GCN

The model is a faithful port:
- same layers (relation-aware graph convolution with self-loops);
- same GRU that evolves relation vectors;
- same time gate;
- same static entity-word graph and angle constraint;
- same ConvTransE / ConvTransR decoders;
- same loss: 0.7 × entity + 0.3 × relation + static;
- same initialisations;
- same model selection, by the validation raw entity MRR.

### B2. What changed in the engineering (not in the maths)

- **No DGL.** Message passing is done with PyTorch `index_add_`. The per-relation averaging that RE-GCN does with a Python loop is vectorised.
- **Graphs built once.** Daily graphs are built once and kept on the GPU. RE-GCN rebuilt them every step.
- **Evaluation precomputed.** Queries and time-aware filters are computed once per test day.
- **One folder per run.** Each experiment gets its own folder `runs/<name>/` with:
  - `config.json`, the exact settings;
  - `log.txt`;
  - `history.json`, per-epoch loss and validation;
  - `checkpoint.pt`, the best epoch;
  - `results.json`, test results;
  - `breakdown.json`.

  An existing folder is never overwritten.
- **Settings in YAML files.** `configs/icews18_baseline.yaml` and `configs/icews0515_baseline.yaml`; any value can be changed from the command line.
- **Early stopping.** Training stops after 5 epochs without validation improvement; the epoch kept is still the best one. RE-GCN trains a fixed number of epochs, and its best epoch on ICEWS18 was around 21–23 of 40.
- **Gradient clipping.** RE-GCN clips gradients at norm 1.0; we do the same.

### B3. Proof that the new code equals the original

1. **Same weights, same numbers.** We loaded the same random weights into both implementations:
   - losses were identical;
   - entity scores differed by at most 2·10⁻⁷ (random weights) and 1·10⁻⁵ (trained weights);
   - the static loss matched exactly (13911.8125).
2. **Same checkpoint, same test result.** The checkpoint trained with the original code, evaluated by the new code, gives exactly the original's test numbers: 30.93 / 32.52 (single-step raw / filtered MRR) and 27.74 / 29.02 (multi-step).
3. **Training from scratch.** The new code (seed 43), trained from scratch, reaches the same level: 27.66 multi-step raw MRR, against 27.74 for the original.

---

## Part C. The new part: economic indicators

This is the project's contribution. Three new steps link each event to the economy of the countries involved.

### C1. Entity → country lookup (`deepworld/features/country_map.py`)

ICEWS entities are people ("Xi Jinping"), groups ("Police (Nigeria)") and countries ("Egypt"). To give
an entity its country's economy, we need its country. The rules below are applied in order, and the rule used is saved for every entity.

1. **bracket**: the name contains a country in its last bracket, e.g. "Citizen (India)" → IND.
2. **name**: the name is itself a country, e.g. "Egypt" → EGY.
3. **dictionary**: the official ICEWS actor dictionary (Harvard Dataverse, doi:10.7910/DVN/28118, 108,005 actors). It looks up the actor's name, then its aliases. Examples: "Xi Jinping" → CHN, "Kim Jong-Un" → PRK.
4. **unknown**, when none of the above gives one country. Kinds of unknown:
   - generic words, e.g. "Parliament";
   - ambiguous: linked to several countries;
   - not a country, e.g. "United Nations", "NGOs";
   - not found.

Country names are converted to ISO-3 codes with `country_converter`.
- Every code is checked against the official list.
- Names the library cannot convert are handled by a reviewed manual list, e.g. "Occupied Palestinian Territory" → PSE.
- Unreviewed names stop the build with an error, so a silent wrong mapping cannot happen.

| | ICEWS18 | ICEWS05-15 |
|---|---|---|
| entities mapped to a country | 22,059 / 23,033 (95.8%) | 9,996 / 10,488 (95.3%) |
| distinct countries | 228 | 228 |
| test events whose subject has a country | 95.7% | 95.8% |
| test events where subject or object has a country | 99.6% | 99.5% |

Output: `datasets/features/<dataset>/entity_country.csv` (entity id, name, ISO-3, rule used).

### C2. Economic data (`scripts/download_econ.py`, `configs/indicators.yaml`)

15 indicators in two groups, all downloaded from the official APIs:

| Group | Source | Indicators | Frequency |
|---|---|---|---|
| slow | World Bank WDI | GDP growth, GDP per capita (log), population (log), inflation, unemployment, trade % GDP (log), FDI % GDP, military spending % GDP, aid received % GNI | yearly |
| slow | IMF WEO historical forecasts | real GDP growth, CPI inflation, current account % GDP, **as published** in each Spring/Fall edition | twice a year |
| fast | IMF monthly statistics (successor of IFS) | CPI inflation y/y, exchange rate vs USD y/y change, reserves y/y change | monthly |

Indicators can be picked by group or by name with a flag (see Part D).

### C3. The leakage-safe economic table (`deepworld/features/econ_table.py`)

For every day of the dataset and every country, the table holds the values a person could have known
**on that day**. The rules:

- **Publication delay.** A value becomes usable only after it would have been published.
  - WDI year Y: usable from 1 January of Y+2. For example, 2016 data is usable from 2018-01-01.
  - IMF monthly value for month M: usable 3 months after M. For example, March 2018 is usable from 2018-06-01.
  - WEO: the Spring edition from 30 April and the Fall edition from 31 October; we use that edition's estimate for the current year.
- **Forward fill.** Until a newer value is published, the last published value is kept. If the last value is too old (more than 2 years for WDI, 6 months for IMF), it counts as missing.
- **Standardisation.**
  - Mean and standard deviation are computed **on the training days only**, then applied to all days.
  - Values are clipped at ±5.
  - Heavy-tailed rates use a signed log.
- **Missing values** are set to 0, and a separate 0/1 "missing" flag is added for each indicator. The model can tell "average" from "unknown".
- **Audit.** For every indicator and every day, the build checks that no value is used before its publication date. Result: the minimum gap is 0 days, meaning a value is first used on its publication date and never earlier, for all 15 indicators on both datasets.
- **Spot check by hand.** The table for Egypt and the USA on 2018-06-12 equals the raw downloaded values: WDI 2016, WEO Spring 2018, IMF March 2018.

Coverage: share of (country, day) cells that have a value, test period.

| Indicator | ICEWS18 | ICEWS05-15 | median age of the value (days, ICEWS18) |
|---|---|---|---|
| WDI (9 indicators) | 60.5% – 92.1% | 62.3% – 93.0% | ~518 |
| WEO (3) | 82.9% – 83.8% | 81.0% – 81.3% | 106 |
| IMF monthly (3) | 77.0% – 79.4% | 76.2% – 78.7% | 77 |

Output: `datasets/features/<dataset>/econ_table.npz` (+ `.json` description) and `report.json`.

### C4. How the model uses the indicators (`deepworld/models/fusion.py`)

Inside RE-GCN, each history day updates every entity's vector `h`. Right after that update (after the
time gate), the fusion module adds economic information. For each entity:

1. Look up its country's row of the table on that history day: 15 values + 15 missing flags.
2. An encoder (a small 2-layer network, 30 → 64 → 200) turns this row into a vector `z` of the same size as `h`.
   Entities without a country get a learned "unknown" vector instead.
3. A **gate** decides how much of `z` to add, per dimension: `g = sigmoid(W [h ; z])`.
4. New vector: `h' = h + g · z`.

Notes:
- **Leakage.** The features come from the history day, which is always before the predicted day, so no information from the predicted day is used.
- **Size.** This adds 95,384 parameters, under 1% of RE-GCN itself (11.08 million on ICEWS18, 7.88 million on ICEWS05-15).
- **Monitoring.** The average gate value is logged every epoch.
  - 0 would mean the model ignores the economy.
  - A clearly non-zero value shows it uses it.

### C5. Making sure the model really uses the indicators

The professor asked that the indicators not be ignored. We measure this in two ways:

- **Shuffle test at test time.** The trained model is tested twice:
  - once with the true table;
  - once with the countries' rows swapped (Egypt gets another country's economy, and so on), using a fixed random permutation in which no country keeps its own row.

  If the model uses the right country's economy, the score drops.
- **Shuffled training control (`--econ shuffled`).** A model trained from the start with the swapped table. It has the same number of parameters and the same amount of "extra input", but the wrong information. If the true table beats it, the gain comes from the economic content, not from the extra parameters.

---

## Part D. How to run things

From `deepworld/`, with the `regcn` conda environment active:

```
python -X utf8 scripts/download_econ.py                              # download WDI / WEO / IMF data
python -X utf8 scripts/build_features.py --dataset ICEWS18           # country lookup + economic table
python -X utf8 scripts/train.py configs/icews18_baseline.yaml        # plain RE-GCN
python -X utf8 scripts/train.py configs/icews18_baseline.yaml --econ on                 # + all 15 indicators
python -X utf8 scripts/train.py configs/icews18_baseline.yaml --econ on --groups slow   # only WDI + WEO
python -X utf8 scripts/train.py configs/icews18_baseline.yaml --econ on --indicators weo_gdp_growth,imf_cpi_inflation
python -X utf8 scripts/train.py configs/icews18_baseline.yaml --econ shuffled           # control
python -X utf8 scripts/analyze.py runs/<run folder>                  # breakdown by event type / country group
python -X utf8 scripts/summarize.py --dataset ICEWS18                # mean ± std over seeds
python -X utf8 scripts/run_experiments.py                            # the full experiment list, one by one
python -X utf8 scripts/inspect_data.py --dataset ICEWS18             # look at the data
```

---

## Part E. Known limitations

- **WDI and IMF monthly values are today's versions.** Countries revise past numbers, and we downloaded the current values, not the values as first published. The publication delays prevent using future periods, but small later corrections are included. WEO does not have this problem: we use the value as published in each edition.
- **Country income groups** (used only to break results down, not by the model) are the World Bank's current classification.
- **Unmapped entities.** About 4–5% of entities have no country (international organisations, generic words, ambiguous names). They get the learned "unknown" vector.
- **ICEWS05-15 static graph.** The original authors' entity-word file is not shipped for ICEWS05-15; we build it with the same rule as their `ent2word.py`.
- **History length.**
  - ICEWS18: we use history 3, the same as our reproduction above (the paper's best setting for ICEWS18 is 6).
  - ICEWS05-15: we use 10, as in the paper.
