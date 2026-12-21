# Report 2: Results

For the later ten-epoch study, country-ID control, memory variants and hybrid predictor, see the [presentation report](study.md). This file describes the earlier economic-feature study with validation-based stopping.

DeepWorld: forecasting world events with temporal graph neural networks and economic indicators.
Ali Khalaf, Hazem Montasser. What the code does and why is in `01_modifications.md`.

## How to read the numbers

- **Task.** For each test event `(subject, relation, ?, day)`, rank all entities. The true object should be near the top.
  - Each event is asked in both directions: the object is hidden, then the subject.
  - Test size: ICEWS18 99,090 queries; ICEWS05-15 92,318 queries.
- **MRR** is the mean of 1/rank, shown ×100. **H@k** is the % of queries with the answer in the top k.
- **Filtered** (time-aware) does not count other entities that are also correct answers on the same day.
  - It is the fairer number, and the one we use for conclusions.
  - The RE-GCN paper reports **raw** only, so raw is shown when comparing with the paper.
- **Multi-step.** The model predicts the whole test period from the history known at the end of validation. This is the paper's main setting and the realistic forecasting case.
- **Single-step.** The true events of the previous days are given before each test day.
- **Seeds and selection.**
  - Every number is the **mean ± standard deviation over 3 seeds** (42, 43, 44).
  - The best epoch is chosen by validation raw MRR, as in RE-GCN.
  - Training stops after 5 epochs without improvement.
- **Model names.**
  - **RE-GCN** = plain baseline.
  - **+econ** = RE-GCN with the 15 indicators (slow: WDI + WEO; fast: IMF monthly) fused into the entity embeddings.
- **History length.** ICEWS18 uses 3 days of history; ICEWS05-15 uses 10, as in the paper.

---

## 1. Baseline reproduction (comparison with the paper)

Raw metrics, multi-step, mean of 3 seeds:

| Dataset | Model | MRR | H@1 | H@3 | H@10 |
|---|---|---|---|---|---|
| ICEWS18 | RE-GCN, paper | 27.51 | 17.82 | 31.17 | 46.55 |
| ICEWS18 | RE-GCN, ours | 27.81 | 17.96 | 31.51 | 47.13 |
| ICEWS05-15 | RE-GCN, paper | 38.27 | 27.43 | 43.06 | 59.93 |
| ICEWS05-15 | RE-GCN, ours | 37.71 | 26.73 | 42.75 | 58.88 |

Single-step, raw MRR (the paper's "w. GT" rows):

| | Paper | Ours |
|---|---|---|
| ICEWS18 | 30.55 | 31.00 |
| ICEWS05-15 | 46.41 | 46.66 |

- **ICEWS18:** reproduced, slightly above the paper.
- **ICEWS05-15:** multi-step is 0.56 MRR below the paper, and single-step is above it.

Two differences could explain the ICEWS05-15 gap:
- the entity-word file for ICEWS05-15 is not shipped with RE-GCN, so we built it ourselves;
- we use early stopping, although the validation curves were already flat when it stopped.

All our comparisons use our own baseline, trained the same way, so the gap does not affect them.

---

## 2. Main result: does adding the economic indicators help?

Filtered metrics, mean ± std over 3 seeds. The "diff" column is +econ minus RE-GCN in MRR, with the p-value of a Welch t-test over seeds.

**Multi-step (main setting)**

| Dataset | Model | MRR | H@1 | H@3 | H@10 | diff (p) |
|---|---|---|---|---|---|---|
| ICEWS18 | RE-GCN | 29.06 ± 0.19 | 19.52 ± 0.12 | 32.67 ± 0.30 | 47.63 ± 0.22 | |
| ICEWS18 | +econ (all 15) | 29.20 ± 0.02 | 19.65 ± 0.05 | 32.80 ± 0.04 | 47.80 ± 0.06 | +0.14 (p = 0.33) |
| ICEWS05-15 | RE-GCN | 38.62 ± 0.10 | 28.17 ± 0.09 | 43.25 ± 0.29 | 59.02 ± 0.30 | |
| ICEWS05-15 | +econ (all 15) | 38.91 ± 0.28 | 28.46 ± 0.38 | 43.36 ± 0.37 | 59.48 ± 0.39 | +0.29 (p = 0.21) |

**Single-step**

| Dataset | Model | MRR | H@1 | H@3 | H@10 | diff (p) |
|---|---|---|---|---|---|---|
| ICEWS18 | RE-GCN | 32.56 ± 0.13 | 22.37 ± 0.20 | 36.67 ± 0.13 | 52.48 ± 0.13 | |
| ICEWS18 | +econ (all 15) | 32.59 ± 0.03 | 22.41 ± 0.06 | 36.59 ± 0.04 | 52.66 ± 0.05 | +0.03 (p = 0.69) |
| ICEWS05-15 | RE-GCN | 47.91 ± 0.19 | 37.18 ± 0.12 | 53.79 ± 0.38 | 68.37 ± 0.25 | |
| ICEWS05-15 | +econ (all 15) | 48.16 ± 0.15 | 37.35 ± 0.19 | 54.03 ± 0.13 | 68.88 ± 0.07 | +0.25 (p = 0.16) |

**What this means.**
- **ICEWS18:** no measurable effect. The +0.14 is smaller than the seed-to-seed spread of the baseline.
- **ICEWS05-15:** a small improvement on every metric. MRR is up 0.29 multi-step and 0.25 single-step; H@10 is up 0.46 and 0.51.
  - It also shows on validation, for every seed. Validation MRR levels off around 48.5–48.7 with econ and 48.1–48.3 without.
  - With only 3 seeds it is **not statistically significant** (p ≈ 0.2).
- **Why ICEWS05-15 more than ICEWS18.** ICEWS18 covers only 10 months, so the yearly indicators hardly change inside it. ICEWS05-15 covers 11 years, including the 2008–09 crisis, so the economy really moves over time and carries more information.
- **Side effect: more stable results.** On ICEWS18, +econ has a much smaller spread across seeds (± 0.02 against ± 0.19).

---

## 3. Does the model use the economic data? (shuffle tests)

### 3a. Shuffle at test time

We take the trained +econ model and test it again with the countries' rows of the economic table swapped. Each country gets another country's numbers, through a fixed permutation in which no country keeps its own row.

| Dataset | Model | Mode | MRR, real table | MRR, shuffled table | drop |
|---|---|---|---|---|---|
| ICEWS18 | +econ (all) | multi-step | 29.20 ± 0.02 | 28.17 ± 0.02 | **1.02 ± 0.02** |
| ICEWS18 | +econ (all) | single-step | 32.59 ± 0.03 | 31.55 ± 0.03 | 1.04 ± 0.06 |
| ICEWS18 | +econ (slow only) | multi-step | 29.04 ± 0.12 | 28.03 ± 0.20 | 1.01 ± 0.08 |
| ICEWS18 | +econ (fast only) | multi-step | 28.97 ± 0.12 | 28.77 ± 0.07 | 0.20 ± 0.06 |
| ICEWS05-15 | +econ (all) | multi-step | 38.91 ± 0.28 | 36.13 ± 0.31 | **2.78 ± 0.22** |
| ICEWS05-15 | +econ (all) | single-step | 48.16 ± 0.15 | 45.27 ± 0.20 | 2.89 ± 0.19 |

The model clearly does **not ignore** the indicators. Giving it the wrong country's numbers costs:
- about 1 MRR point on ICEWS18;
- about 2.8 points on ICEWS05-15, worse than having no economic module at all.

### 3b. Trained from the start on shuffled data (control)

A drop in 3a proves that the model reads the table. It does not prove that the economic *meaning* helps.
- Each country's row of indicators is almost unique, and the slow indicators stay the same for months.
- So the model could use the row only as a "fingerprint" of the country, like an extra ID, without understanding the economics.

To separate the two, we trained models from the start with the table permanently shuffled. Every country always gets the same wrong row, so the fingerprint is kept but the economic meaning is wrong.

| Dataset | Model | Multi-step MRR | Single-step MRR |
|---|---|---|---|
| ICEWS18 | RE-GCN | 29.06 ± 0.19 | 32.56 ± 0.13 |
| ICEWS18 | +econ, real table | 29.20 ± 0.02 | 32.59 ± 0.03 |
| ICEWS18 | +econ, shuffled table (control) | 29.16 ± 0.10 | 32.63 ± 0.05 |
| ICEWS05-15 | RE-GCN | 38.62 ± 0.10 | 47.91 ± 0.19 |
| ICEWS05-15 | +econ, real table | 38.91 ± 0.28 | 48.16 ± 0.15 |
| ICEWS05-15 | +econ, shuffled table (control) | 38.72 ± 0.13 | 48.11 ± 0.06 |

The completed [Kaggle runs](../kaggle_out/shuffled/runs/) replace the earlier partial comparison. On ICEWS05-15 the real table led the shuffled control by 0.19 multi-step MRR points. The later static country-ID control in the [follow-up](study.md) tests how much can be gained without time-varying values.

On ICEWS18 the control is as good as the real table: the difference is 0.04, p = 0.59. So on ICEWS18 the economic meaning adds nothing measurable.
- The large drop in 3a happens because the model has learned to rely on the "fingerprint".
- This also explains why the fast monthly indicators show only a small drop. They change every month, so they work less well as a fingerprint.

### 3c. Gate values

The gate decides how much economic signal is added: 0 = nothing, 1 = everything. Its average at the best epoch:

| Model | ICEWS18 | ICEWS05-15 |
|---|---|---|
| +econ, all | 0.021 – 0.027 | 0.008 – 0.010 |
| +econ, slow only | 0.025 – 0.038 | |
| +econ, fast only | 0.009 – 0.016 | |
| +econ, shuffled control | 0.019 – 0.023 | |

The gate is small but not zero. Combined with the 3a drops, the economic vector does change the entity vectors in a way the model depends on. A small average gate can still matter, because it multiplies a vector `z` that can be large.

---

## 4. Slow and fast indicators

### ICEWS18

| Indicators | Multi-step MRR | Single-step MRR | diff vs RE-GCN (multi, p) |
|---|---|---|---|
| none (RE-GCN) | 29.06 ± 0.19 | 32.56 ± 0.13 | |
| slow (WDI + WEO, 12) | 29.04 ± 0.12 | 32.59 ± 0.05 | −0.02 (p = 0.90) |
| fast (IMF monthly, 3) | 28.97 ± 0.12 | 32.56 ± 0.13 | −0.09 (p = 0.53) |
| slow + fast (15) | 29.20 ± 0.02 | 32.59 ± 0.03 | +0.14 (p = 0.33) |

None of the groups changes ICEWS18 results measurably. Only the full set comes out above the baseline, and only slightly.

### ICEWS05-15

| Indicators | Multi-step MRR | Single-step MRR | Multi-step change from RE-GCN |
|---|---:|---:|---:|
| None (RE-GCN) | 38.62 ± 0.10 | 47.91 ± 0.19 | — |
| Slow | 38.88 ± 0.35 | 48.17 ± 0.06 | +0.26 |
| Fast | 38.54 ± 0.04 | 48.09 ± 0.13 | −0.08 |
| Slow and fast | 38.91 ± 0.28 | 48.16 ± 0.15 | +0.29 |

The combined model averages 0.03 points more than slow indicators alone. See the [full table](tables_ICEWS05-15.md) and [training details](study.md) for the resumed fast-only run.

---

## 5. Breakdown by event type and by the subject's country (multi-step, filtered MRR)

Event types follow the CAMEO codes:
- **economic cooperation** (5 relations): cooperate economically, intend / appeal / demand / reject economic cooperation;
- **sanctions** (13–14 relations): impose, ease, threaten, refuse to ease, or appeal for easing of sanctions, embargoes and boycotts;
- **aid** (23–24 relations): provide, intend to provide, appeal for, demand, reduce or stop, or reject aid (economic, military, humanitarian, material);
- **protests** (14–18 relations): demonstrations and rallies, violent protests and riots, strikes and boycotts, hunger strikes, blockades, political dissent.

The relation lists are in `deepworld/analysis.py`; the counts differ slightly between the two datasets.

Country groups are World Bank income groups of the subject's country.

**ICEWS18**

| Group | queries | RE-GCN | +econ (all) | +econ (shuffled control) |
|---|---|---|---|---|
| all | 99,090 | 29.06 ± 0.19 | 29.20 ± 0.02 | 29.16 ± 0.10 |
| economic cooperation | 256 | 24.71 ± 1.65 | 25.06 ± 0.96 | 25.06 ± 0.49 |
| sanctions | 744 | 38.56 ± 0.21 | 38.36 ± 1.00 | 37.52 ± 0.52 |
| aid | 1,400 | 32.58 ± 0.34 | 32.98 ± 0.16 | 32.92 ± 0.45 |
| protests | 2,628 | 53.00 ± 0.19 | 53.13 ± 0.36 | 53.16 ± 0.29 |
| high income | 36,099 | 24.22 ± 0.33 | 24.54 ± 0.29 | 24.51 ± 0.26 |
| upper middle income | 21,303 | 27.51 ± 0.34 | 27.64 ± 0.34 | 27.62 ± 0.21 |
| lower middle income | 30,277 | 36.89 ± 0.02 | 36.83 ± 0.11 | 36.75 ± 0.15 |
| low income | 5,565 | 34.60 ± 0.40 | 34.56 ± 0.10 | 34.67 ± 0.21 |
| no country (IGOs, generic) | 5,072 | 17.77 ± 0.40 | 18.05 ± 0.12 | 17.90 ± 0.46 |

**ICEWS05-15**

| Group | queries | RE-GCN | +econ (all) | diff |
|---|---|---|---|---|
| all | 92,318 | 38.62 ± 0.10 | 38.91 ± 0.28 | +0.29 |
| economic cooperation | 346 | 32.61 ± 1.11 | 32.70 ± 0.50 | +0.09 |
| sanctions | 518 | 53.05 ± 1.85 | 53.31 ± 1.90 | +0.26 |
| aid | 1,198 | 41.09 ± 0.20 | 40.49 ± 0.69 | −0.60 |
| protests | 590 | 60.06 ± 0.97 | 60.74 ± 0.36 | +0.68 |
| high income | 31,559 | 38.37 ± 0.38 | 38.72 ± 0.32 | +0.35 |
| upper middle income | 26,792 | 36.92 ± 0.33 | 37.30 ± 0.67 | +0.38 |
| lower middle income | 21,836 | 43.17 ± 0.33 | 43.67 ± 0.25 | +0.50 |
| low income | 7,411 | 41.53 ± 0.43 | 40.81 ± 0.40 | −0.72 |
| no country | 3,852 | 22.31 ± 0.53 | 22.21 ± 0.62 | −0.10 |

**What this means.**
- **Event types are small.** Economic cooperation has 256 / 346 test queries, and the seed-to-seed spread is around 1 MRR point. No event-type difference is reliable.
- **Country groups, ICEWS05-15.** The gain is in the high- and middle-income countries: +0.35 to +0.50. Low-income countries lose a little: −0.72, with a spread of about ±0.4.
  - Missing data does not explain this. The share of values present is 86% for low-income countries, against 75% for high-income ones, which include many small territories, and 91–92% for middle-income ones.
  - With 3 seeds this may be noise; we do not draw a conclusion from it.
- **No country.** For entities without a country, which only get the learned "unknown" vector, nothing changes, as expected.

---

## 6. Conclusions

1. **The baseline is reproduced.** RE-GCN matches the paper on ICEWS18 and comes close on ICEWS05-15. Our re-implementation gives identical numbers to the original code.
2. **The model does not ignore the indicators.**
   - The gate is open, at about 1–3% on average.
   - Giving a country the wrong economic data at test time costs 1.0 MRR on ICEWS18 and 2.8 on ICEWS05-15.
3. **The economic indicators bring a small accuracy gain, only on the long dataset, and it is not yet significant.**
   - ICEWS05-15: +0.29 MRR multi-step, +0.25 single-step, with H@10 about +0.5. It is consistent on validation for all 3 seeds, but p ≈ 0.2 with 3 seeds.
   - ICEWS18 (10 months): no gain.
   - On ICEWS18, a control trained on the wrong countries' data does as well as the real data. There, the module helps only as a country fingerprint, not through economic meaning.
   - On ICEWS05-15 the real features scored 38.91 and shuffled features scored 38.72. Three seeds and a single permutation provide limited evidence about economic content.
4. **Honest summary for the project.** Adding country-level economics to RE-GCN in a leakage-safe way is feasible.
   - It changes what the model relies on.
   - It slightly improves forecasting over an 11-year period.
   - Over a short period, the yearly and monthly indicators carry too little changing information to help.

**Next steps that would strengthen the claim:**
- more seeds on ICEWS05-15, for significance;
- a "vintage" version of WDI/IMF, the values as first published;
- feeding the indicators to the decoder as well, or fusing pairwise subject–object economic differences, which suit trade, sanctions and aid events;
- GDELT, which covers a longer period at finer time steps.

## Where everything is

- **Per-run folders** `deepworld/runs/<experiment>_seed<k>/`, each with:
  - `config.json`: exact settings;
  - `log.txt`: training log;
  - `history.json`: per-epoch loss, validation and gate;
  - `checkpoint.pt`: best model;
  - `results.json`: test metrics, including shuffled-at-test;
  - `breakdown.json`: per category and income group.
- **Tables with all metrics:** `deepworld/reports/tables_ICEWS18.md` and `tables_ICEWS05-15.md`, rebuilt by `scripts/summarize.py`.
- **Experiment list and its log:** `scripts/run_experiments.py`; `runs/queue_log.txt`.
