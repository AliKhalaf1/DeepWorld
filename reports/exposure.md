# Do economics and bilateral relationships improve actor ranking?

**The combined economic decoder improved all three seeds.** Relative to frozen RE-GCN, mean filtered MRR rose from 38.797 to 39.233 (+0.436 points). The effect was concentrated in cross-country queries. The model uses no explicit country ID, history retrieval or frequency mixture. It still has access to country identity indirectly through national profiles, actor names and the graph.

## How to read the results

[Model and paired comparison tables](exposure_tables.md) · [Per-seed CSV](exposure.csv) · [Input inventory](bilateral_sources.json)

We ask which actor best completes a given political event, conditional on the other actor and event type. Each number is time-filtered multi-step entity MRR multiplied by 100. Gains are percentage points. The evaluation covers 92,318 directed ICEWS05-15 test queries, including inverse queries. All models rank 10,488 actors. Higher is better.

### What helped

| Addition | Mean MRR | Change vs frozen RE-GCN |
|---|---:|---:|
| Frozen RE-GCN | 38.797 | — |
| Twelve months of indicators, no actor gate | 38.745 | −0.052 |
| Same history with actor gate | 39.162 | +0.365 |
| Bilateral features alone | 38.982 | +0.184 |
| Both together | 39.233 | +0.436 |
| Both with country assignments shuffled | 38.940 | +0.143 |
| Both fixed at the August 2007 snapshot | 39.430 | +0.632 |

Differences use full precision. The actor gate added 0.417 points to the GRU and improved every seed. Bilateral features added another 0.071 on average to the gated model, with a loss on seed 44. Within the bilateral-only runs, trade alone gained 0.086 and aid alone changed the mean by −0.001. Relative GDP and commodity exposure together gained 0.153.

The full model led its shuffled counterpart by 0.293 points. It improved the 42,824 cross-country queries by 1.268 points but lost 0.266 on domestic queries. Repeated facts gained 0.692 and unseen facts gained just 0.049. Some of the benefit can come from recognizing persistent relationships and actor roles.

### Do changes over time matter?

The initial comparisons covered twelve variants plus the frozen reference. Four additional frozen and shuffled controls checked the two models with bilateral inputs and no explicit country ID. In isolation, current bilateral data beat frozen bilateral data by 0.082 points and shuffled data by 0.140, both on every seed. In the full model the frozen snapshot beat the changing inputs by 0.196 points on average and on all three seeds. We therefore added two exploratory runs per seed to separate national and bilateral updates.

| National history | Bilateral inputs | MRR |
|---|---|---:|
| Frozen | Frozen | 39.430 |
| Current | Frozen | 39.337 |
| Frozen | Current | 39.315 |
| Current | Current | 39.233 |

Updating either source alone lowered the full model's score on every seed relative to freezing both. The frozen control still contains a historical 12-month sequence, and the gate still depends on the current actor embedding. It is a test of updating the economic inputs across forecast origins. The results cannot distinguish stale measurements, feature drift, overfitting and persistent country identity as explanations.

With an explicit ID, adding the full set of economic inputs increased MRR from 38.903 to 39.016 (+0.113). Freezing the economic inputs scored 39.064. These experiments support a benefit from economic profiles and specific bilateral links. They leave the value of updating economic conditions unresolved.

### Event types and forecast horizon

The [replay](../scripts/analyze_exposure.py) checks each saved decoder against its recorded MRR and Hits scores and writes [group results](exposure_groups.csv). Group assignments follow the existing [event categories](../deepworld/analysis.py), including both directions of each fact.

| Test slice | Queries | RE-GCN | Full economics | Frozen economics |
|---|---:|---:|---:|---:|
| Days 1–90 | 23,494 | 37.891 | 38.540 | 38.743 |
| Days 91–180 | 23,890 | 37.884 | 38.038 | 38.280 |
| Days 181–370 | 44,934 | 39.757 | 40.231 | 40.399 |
| Economic cooperation | 346 | 32.920 | 32.380 | 33.729 |
| Sanctions | 518 | 53.864 | 53.554 | 54.452 |
| Aid | 1,198 | 40.738 | 40.767 | 41.213 |
| Protests | 590 | 60.049 | 60.397 | 60.219 |

The full model improved each horizon on average, but its overall gain did not extend to sanctions or economic cooperation. These small event subsets warrant caution.

## Experimental design

We started from the [three ten-epoch RE-GCN checkpoints](../runs/) with economic fusion disabled. Each seed uses exactly the same saved graph weights across its variants. The graph encoder and ConvTransE decoder stay frozen. No frequency fusion, historical memory or test-event updates enter the scores. We fit the new decoders locally on an RTX 2080 Super Max-Q. Rerunning the three frozen models reproduced all earlier baseline MRRs to four decimal places. Seed 44's Hits@10 changed by one query relative to the previous 4090 evaluation. Every paired comparison below uses the same local runtime and checkpoint within each seed. The new decoder learns an additive correction using cross-entropy over all candidates. It starts at zero so all configurations initially reproduce the original logits.

- **Training.** Each of twelve forecast origins between days 956 and 2872 contributes 4,096 sampled training facts and their inverses within a 370-day horizon. Each epoch contains 98,304 directed queries, with identical sample and batch order across variants for a given seed. The backbone has already been fitted on the training split, so these overlapping windows are training examples.
- **Optimization.** AdamW uses learning rate 0.001, weight decay 0.00001, gradient clipping at 1 and batches of 512. Each variant trains for up to five epochs, with patience two. Highest filtered validation MRR selects the epoch. Validation counts strictly higher scores. Test ranking uses the repository sort.
- **Evaluation.** The validation history ends on day 3242. Test history includes training and validation through day 3646 (December 26, 2014). The graph input comprises the last ten observed days. National and bilateral inputs stay fixed at that origin for the entire forecast. We separately report 55,554 repeated and 36,764 unseen queries. The country breakdown covers 42,256 domestic, 42,824 cross-country and 7,238 incompletely mapped queries.
- **Comparability.** The country-ID control here adds a learned 32-dimensional country vector at the decoder. The [previous joint control](country_econ.md) trained the backbone itself and then added memory. Comparing numerical gains across these two protocols would mix several changes.

## Decoder

The [model](../deepworld/models/exposure.py) forms a 32-dimensional query from the subject and directed relation embeddings. It adds one or both of the following scores to the frozen logits.

### Actor exposure

The [monthly features](../deepworld/features/exposure.py) contain the latest available reading and the preceding eleven month-ends for 15 indicators. For each month we include values, missing flags and differences since the previous month. A change is zero if either reading is missing. A GRU produces a country vector. The levels variant uses only the current values and flags. The country-ID variants add a learned country vector.

Each actor gets a sigmoid gate derived from its frozen graph state and a coarse role inferred from its name. The gate lets two actors in the same country respond differently. A simple label rule recognizes ten broad categories. It leaves 8,293 of 10,488 labels unclassified, including many personal names. Those actors still have individual graph embeddings. The trajectory-only variant omits this gate.

For country state z, actor gate g, subject s, candidate o and query q, the actor score is

```text
x(actor) = g(actor) ⊙ z(country(actor))
actor score = linear([q, q ⊙ x(s)]) · x(o)
```

Unknown countries have zero actor vectors. A shared country vector still permits learning stable national identity. The controls below measure how much the correct data and its changes matter.

### Bilateral relationships

A separate linear layer converts the same query into weights over the directed country pair. The model scores each candidate country once and assigns that score to its actors. The full model sums the two corrections. Zero pair vectors represent domestic and unmapped pairs. The 16 bilateral inputs fall into three groups.

- **Trade (8).** Export and import partner shares in both directions, plus each country's export and import concentration, measured by the sum of squared partner shares.
- **Aid (4).** The recipient's share of the donor's disbursements and the donor's share of the recipient's inflows, in both directions.
- **Macroeconomics (4).** The log GDP ratio divided by four and three shared commodity exposures. A country's exposure is its previous year's commodity export share times the corresponding annual global log price change. The pair uses the smaller absolute exposure with the sign of that change, scaled by ten. This proxy measures shared export exposure and omits import dependence.

Partner shares use log(1 + 100 × share). Shares are computed within mapped countries. Negative flows are clipped at zero and absent flows contribute zero, so missing reporting can resemble an absent relationship. The bilateral score cannot distinguish two candidates in one country. A correct actor can still gain rank on a domestic query if an international competitor moves down.

### Controls and limitations

The frozen controls use one common snapshot at day 956 (August 15, 2007), the first training origin, throughout fitting and evaluation. The shuffled controls use a fixed derangement of known countries with seed 12345 for the national inputs and both axes of the pair table. The real actor labels and explicit country IDs, when present, are retained. These controls retrain the same architecture. A single permutation cannot test every alternative mapping.

The study is exploratory. Three seeds on one previously examined test split measure run-to-run variation. Selecting whichever of many test rows scores highest can overstate out-of-sample performance. National and bilateral values can contain later revisions. A forecast-date cutoff and reporting lags mitigate look-ahead, but these archives do not reconstruct all data vintages.

## Data and reproducibility

The [builder](../scripts/build_bilateral.py) admits annual observation y from January of y + 2. The primary test therefore uses 2012 bilateral data, with 30,162 directed trade pairs, 3,179 aid pairs, GDP for 197 countries and nonzero commodity exposure for 168. The table spans 2002–2013. The branch includes the derived [bilateral input](../datasets/features/ICEWS05-15/bilateral.npz) and source hashes. The raw archives stay outside Git.

- Trade and GDP come from [CEPII Gravity, version 202211](https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=8) by Conte, Cotterlaz and Mayer (2022), CEPII Working Paper 2022-05, Etalab 2.0. We transform the BACI flows into partner shares and concentration indices.
- Aid comes from [OECD DAC2A disbursements](https://sdmx.oecd.org/public/rest/data/OECD.DCD.FSD,DSD_DAC2@DF_DAC2A,1.1/..206.USD.V?startPeriod=2002&endPeriod=2013&format=csvfile), measure 206, current USD.
- Commodity inputs use World Bank [fuel](https://data.worldbank.org/indicator/TX.VAL.FUEL.ZS.UN), [food](https://data.worldbank.org/indicator/TX.VAL.FOOD.ZS.UN) and [ores and metals](https://data.worldbank.org/indicator/TX.VAL.MMTL.ZS.UN) export shares, plus nominal [Pink Sheet annual price indices](https://datacatalog.worldbank.org/search/dataset/0038238/commodity-prices-history-and-projections) for energy, food and metals.

Rebuild the summary from committed JSON with `python -X utf8 scripts/summarize_exposure.py`. No weights or external downloads are needed for this step.

For training, follow the [environment and benchmark instructions](../README.md). Each matched backbone needs its local `checkpoint.pt`, `config.json` and `backbone.json`. To regenerate missing weights from scratch in a separate folder, run the first loop below. The existing ablation runner also fits an optional memory model which this experiment ignores. The second command fits all economic variants in a new output folder.

```powershell
foreach ($seed in 42,43,44) {
    python scripts/run_ablation.py off $seed --runs-dir rerun --seconds 21600
}
python -X utf8 scripts/train_exposure.py --backbones rerun --out rerun/exposure
python -X utf8 scripts/summarize_exposure.py --runs rerun/exposure --out rerun/reports
python -X utf8 scripts/analyze_exposure.py --backbones rerun --runs rerun/exposure --out rerun/reports/exposure_groups.csv
python -X utf8 -m unittest discover -s tests -v
```

To rebuild the derived input independently, install `requests` and `openpyxl` alongside pandas and run `python scripts/build_bilateral.py --download` in a separate checkout. New data releases may change the hashes. Original model weights and newly fitted decoder weights stay local.
