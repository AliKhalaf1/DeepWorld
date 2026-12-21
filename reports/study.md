# DeepWorld | What helps forecast the next actor?

**The most reliable gain came from past events.** On ICEWS05-15 the ten-epoch RE-GCN baseline averaged 38.80 filtered multi-step MRR. Adding graph memory alone raised it to 40.22. With economic features, the backbone scored 38.98, graph memory scored 40.76 and the hybrid of learned memory and historical frequencies scored **41.33**.

**Country context mattered. We have not established a benefit specific to changing economic conditions.** With identical graph memory, real economics beat a fixed shuffle by 0.46 points and lost to a static country ID by 0.24. A model can recognize a country from its indicators without learning the impact of economic changes. The ID embedding has its own parameterization, so this comparison cannot identify a causal effect.

The [PowerPoint](DeepWorld.pptx) includes speaker notes. The [control data](controls.csv) gives per-seed results, selected mixture weights and paths to the supporting JSON. The [initial study](global_memory_results.md) includes the original one-epoch pilot and the [earlier score breakdown](icews0515_ablation.csv). The short pilot is excluded from all averages below.

## 1. What the model predicts

Given a subject, relation and future date, the model ranks all 10,488 possible objects. For example, given an actor requesting aid, which actor receives the request? Each observed event also generates an inverse query, so the model predicts the original subject as well. The system ranks participants conditional on an event type. It does not estimate whether an event will occur.

The 11-year ICEWS05-15 split contains 368,868 training, 46,302 validation and 46,159 test facts. We trained on days 0–3242, validated on 3243–3646 and tested on 3647–4016. At validation the model sees history through the last training day. At test it sees training and validation history through day 3646. It receives no ground-truth updates during the 370-day forecast. The entire test split gives 92,318 directed queries.

MRR averages the reciprocal of the true actor's rank. Hits@k counts the fraction ranked in the first k. All reported scores are multiplied by 100. Time-aware filtering removes other actors that correctly answer that same query on that day, only when measuring ranks. Raw ranking keeps all candidates. Reported uncertainty is sample standard deviation across seeds 42, 43 and 44. Results are descriptive for a single historical split.

## 2. Architecture

The training and inference paths share the graph encoder. Everything after the frozen actor scores is optional.

```mermaid
flowchart TD
    A["Actor and word graph"] --> B["Initial 200-dimensional actor states"]
    B --> C["Ten daily graphs · relation GRU and two graph layers"]
    C --> D["Time gate and optional country gate"]
    E["Released indicators or static country ID"] --> D
    D --> F["ConvTransE · actor logits"]
    D --> R["ConvTransR · auxiliary relation task"]
    H["Full history through the forecast origin"] --> I["32 past candidates per query"]
    I --> J["Two-head attention · global and local corrections"]
    F --> J
    J --> K["Corrected actor probabilities"]
    H --> L["Normalized answer counts"]
    K --> M["Validation-weighted mixture"]
    L --> M
    M --> N["Rank all 10,488 actors"]
```

### The temporal graph backbone

The [data loader](../deepworld/data/dataset.py) constructs one directed graph per observed day with inverse edges. ICEWS05-15 has 251 forward relation types and 502 directed types. The graph window contains the latest ten days. During backbone training each step predicts one day from earlier days, with the target days visited in shuffled order. The graph state is recomputed for each window.

1. **Static initialization.** Learned actor and word vectors have 200 coordinates. The static graph connects actors to type and country words parsed from their names. A block-diagonal relational layer with 100 blocks produces normalized initial actor states. Even the baseline can infer some country information.
2. **Relation evolution.** For each day and directed relation, pool the previous vectors of distinct participating actors. Concatenate the mean with the learned base relation vector. A GRU with a 400-dimensional input updates a 200-dimensional relation state. The pool is zero for an unused relation.
3. **Actor evolution.** Two graph layers transform each sender state plus its relation vector and average incoming messages at the recipient. Each layer adds an actor self-loop using a different transform for inactive actors, then applies a rectified activation and dropout. A sigmoid gate computed from the previous state interpolates between the normalized graph update and the previous state. The gate acts independently on each coordinate.
4. **Country fusion.** The optional country signal is added after the time gate, on every history day. Its output becomes the next day's input. The final actor states are normalized for decoding.

See [REGCN](../deepworld/models/regcn.py), the [graph layers](../deepworld/models/layers.py) and [graph construction](../deepworld/data/graphs.py). The repository's normalization switch uses L2 normalization.

### Economic features and controls

The [country mapping](../deepworld/features/country_map.py) links 9,996 of 10,488 actors to 228 countries. A learned unknown-country vector handles other actors. The [indicator catalogue](../configs/indicators.yaml) defines nine annual World Bank indicators, three IMF World Economic Outlook series and three monthly IMF series. The monthly features cover inflation, currency depreciation and reserve growth. The project uses monthly IMF successor series for the proposed IFS group.

The [feature builder](../deepworld/features/econ_table.py) uses publication lags, WEO editions and staleness limits. It standardizes with training rows, clips to ±5 and represents missing values as zero plus an explicit missing flag. For all 15 features, the daily network maps 30 inputs through 64 hidden units and a ReLU to a 200-dimensional vector z. Given an actor vector h, [fusion](../deepworld/models/fusion.py) computes

```text
g = sigmoid(W [h, z] + b)
new actor state = h + g ⊙ z
```

The shuffle permutes known country rows once with seed 12345 and keeps that mapping during training and evaluation. The country-only control replaces the input projection with a learned 64-dimensional lookup and uses the same ReLU, projection and gate. It receives zero economic columns. It can distinguish countries but has no time-varying numeric signal. The architecture changes its parameter count. WDI and monthly data can contain revisions even when the simulated publication lag is respected.

### Scoring and optimization

[ConvTransE and ConvTransR](../deepworld/models/decoder.py) stack two vectors as channels, run 50 width-three convolution filters and project the flattened output to 200 dimensions. Batch normalization, ReLU and dropout regularize the decoder. ConvTransE scores every candidate by a dot product against its tanh-transformed state. ConvTransR takes the two actors and scores all directed relations.

The [backbone trainer](../deepworld/train.py) minimizes 0.7 times actor cross-entropy plus 0.3 times relation cross-entropy plus the static penalty. The latter penalizes cosine similarity below the cosine of an angle that grows by 10 degrees per history step, with weight 0.5. Adam uses learning rate 0.001, weight decay 0.00001 and gradient clipping at 1. The best single-step raw entity validation MRR selects the backbone.

### Query-aware historical memory

The [historical index](../deepworld/models/global_memory.py) considers only directed events through the forecast origin. It retrieves up to 32 distinct objects. Exact subject–relation matches take priority. Other neighbors of the subject fill remaining slots. Each list orders objects by log(1 + count) − 0.55 log(1 + age in days). Retrieval never uses the target object. The 64-slot control doubles capacity with the same ranking rule.

The query combines subject, relation and log forecast horizon. Each retrieved object contributes its embedding, the last relevant relation, its score relative to the largest frozen logit and ten historical statistics. These statistics encode exact match, exact count and age, pair count and age, exact fraction, total and recent object degree, time since the object's last event and whether the last pair relation matches. Two optional inputs encode economic cosine similarity over jointly observed indicators and a coverage flag. Graph-only memory sets both to zero.

Two attention heads pool masked keys and values at width 64. The **global** correction projects the pooled context back to actor space and scores every candidate. The **local** correction uses a small network over the query, pooled context, each event value, attention weights and statistics. It updates only the retrieved actors. A scalar sigmoid gate controls their sum.

```text
corrected logits = frozen logits + gate × (global correction + local correction)
```

Zero-initialized output layers start at the original scores. No-history queries retain those scores. The standard module adds 105,026 parameters, about 1.32% of the economic backbone. Local-only and global-only trials refit the active path from scratch. We disabled the unused branch throughout training and evaluation.

The [memory runner](../scripts/train_memory.py) freezes the backbone, caches one state per origin and one decoder vector per unique subject–relation pair, and trains the residual with full-candidate cross-entropy. Twelve overlapping training origins each supply 4,096 forward examples plus inverses within a 370-day horizon. That gives 98,304 directed examples or 384 batches of 256 per epoch. AdamW uses learning rate 0.001, dropout 0.1, at most ten epochs and patience three. Full filtered multi-step validation MRR selects the memory checkpoint. These training windows share a backbone fitted on the training split. They are not independent rolling tests.

### Historical frequencies and the hybrid

For a known subject–relation pair, normalize historical object counts into a distribution f. Let p be the softmax of either the frozen scores or the memory-corrected scores. The final distribution is (1 − α)p + αf. With no matching history the original p is used. [Hybrid evaluation](../scripts/evaluate_hybrid.py) independently selects α from 0, 0.05, 0.10, 0.20, 0.30, 0.40 and 0.50 by filtered validation MRR for each seed and predictor. Ties use the first maximum. No test scores choose the weight.

## 3. The evidence

### Economics with validation-based stopping

The [ICEWS18](tables_ICEWS18.md) and [ICEWS05-15](tables_ICEWS05-15.md) tables use the original backbone training protocol, up to 40 epochs with patience five. These numbers exclude memory.

| Features | ICEWS18 filtered MRR | ICEWS05-15 filtered MRR |
|---|---:|---:|
| No added features | 29.06 ± 0.19 | 38.62 ± 0.10 |
| Slow indicators | 29.04 ± 0.12 | 38.88 ± 0.35 |
| Fast indicators | 28.97 ± 0.12 | 38.54 ± 0.04 |
| All indicators | 29.20 ± 0.02 | 38.91 ± 0.28 |
| All indicators, shuffled | 29.16 ± 0.10 | 38.72 ± 0.13 |

On ICEWS05-15 the three fast-only runs scored 38.496, 38.567 and 38.552. They finished after 19, 17 and 17 epochs, selecting epochs 14, 12 and 12 in one-based numbering. Seed 43 first hit a wall-clock limit at 11 epochs. We resumed its model and optimizer, replayed the day shuffles and restarted dropout from a deterministic seed. The original checkpoint format did not retain the dropout state, so that run is not bit-identical to uninterrupted training. Only its completed result counts. Fast-only trails the plain model by 0.08 points. The combined mean exceeds slow-only by 0.03, too little to isolate a reliable gain from fast features.

### Country information under a matched ten-epoch budget

Here each of the four backbones was trained three times, for exactly 32,420 optimizer updates per seed. All memory models in this table use 32 slots and both score corrections. Economic similarity is disabled inside memory. Frequency and hybrid weights are tuned separately.

| Input to the backbone | Backbone | With graph memory | With frequency fusion | Hybrid |
|---|---:|---:|---:|---:|
| No added features | 38.80 ± 0.42 | 40.22 ± 0.11 | 40.76 ± 0.11 | 41.02 ± 0.11 |
| Shuffled indicators | 38.84 ± 0.21 | 40.30 ± 0.19 | 41.00 ± 0.19 | 40.97 ± 0.20 |
| Real indicators | 38.98 ± 0.43 | 40.76 ± 0.36 | 40.97 ± 0.47 | 41.33 ± 0.28 |
| Static country ID | 39.39 ± 0.52 | 41.00 ± 0.47 | 41.35 ± 0.34 | 41.48 ± 0.34 |

The economic backbone with memory beat no added input by 0.54 points and shuffled economics by 0.46. The latter gaps were +0.60, +0.26 and +0.52 across the three seeds. Yet static country ID led real indicators on two seeds and averaged **41.00 versus 40.76** with memory. This is why the shuffle result alone does not establish that changes in economic conditions drive the gains.

The same ordering holds for the hybrid. With validation-selected weights, the country-ID hybrid averaged **41.48** versus **41.33** for the economic hybrid. The country-ID model led on seeds 42 and 43. The economic model led on 44. Relative to the economic model, the country-ID differences were +0.29, +0.28 and −0.10 points. We cannot infer a general advantage for either from three seeds.

### Which memory pathway matters?

| Variant on identical economic checkpoints | Seed 42 | Seed 43 | Seed 44 | Mean ± SD | Δ from backbone |
|---|---:|---:|---:|---:|---:|
| Backbone | 39.43 | 38.56 | 38.96 | 38.98 ± 0.43 | — |
| Global only | 39.97 | 39.24 | 39.78 | 39.67 ± 0.38 | +0.68 |
| Local only | 41.32 | 40.31 | 40.93 | 40.85 ± 0.51 | +1.87 |
| Both, 32 slots | 41.09 | 40.38 | 40.80 | 40.76 ± 0.36 | +1.78 |
| Both, 64 slots | 41.18 | 40.20 | 40.92 | 40.77 ± 0.51 | +1.79 |

Local-only beat global-only on every seed. Local-only averaged 0.09 points above the full 32-slot correction, with mixed signs by seed. Doubling the retrieval limit changed the mean by 0.01. The direct similarity variant from the [first study](global_memory_results.md) averaged 40.68, down 0.08 from graph memory. The small differences do not justify a claim that larger memory or direct economic similarity helps.

### Combining memory with recurrence

The economic hybrid chose α = 0.10 for all three seeds. Its matched frequency-only baseline selected 0.50, 0.30 and 0.40. The hybrid gained **0.35** points on average over that baseline, with improvements on each seed. It gained **2.35** over the unfused economic backbone.

The following paired differences isolate the effect of including memory in the validation-tuned mixture. Positive values favor the hybrid. Every difference uses unrounded scores from the same backbone.

| Hybrid minus tuned frequency | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---:|---:|---:|---:|
| No added features | +0.058 | +0.277 | +0.428 | +0.254 |
| Shuffled indicators | +0.010 | +0.027 | −0.118 | −0.027 |
| Real indicators | +0.136 | +0.512 | +0.415 | +0.354 |
| Static country ID | +0.137 | +0.069 | +0.184 | +0.130 |

On the real economic checkpoints the following breakdown shows where these gains came from.

| Economic model | Filtered MRR | Hits@1 | Hits@3 | Hits@10 | Repeated MRR | Unseen MRR |
|---|---:|---:|---:|---:|---:|---:|
| Backbone | 38.98 | 28.74 | 43.37 | 59.24 | 54.36 | 15.75 |
| Graph memory | 40.76 | 30.26 | 45.52 | 61.41 | 57.50 | 15.47 |
| Tuned frequency | 40.97 | 30.52 | 45.66 | 61.64 | 59.35 | 13.20 |
| Hybrid | 41.33 | 30.75 | 46.18 | 62.17 | 58.90 | 14.78 |

The 55,554 repeated queries have a matching directed fact in the full prefix. The remaining 36,764 queries are unseen. The hybrid recovers 1.58 MRR points on unseen facts compared with tuned frequency alone, but loses 0.97 there versus the economic backbone. Aggregate improvement therefore reflects better handling of repetition.

**Weight sensitivity.** The project’s fixed α = 0.30 gave 41.54 for the economic hybrid and 41.64 for the country-ID hybrid. These are separate fixed-weight diagnostics. Keeping the validation rule avoids choosing a preferred α after observing the test set. The follow-up comparisons are exploratory because the project has used the same test split across iterations.

### Reference comparison using raw ranks

[Li et al., Table 3](https://arxiv.org/pdf/2104.10353#page=7) reports raw multi-step entity ranking. We use the RE-GCN row without ground-truth updates. The [released code](https://github.com/Lee-zix/RE-GCN/blob/master/src/main.py#L175-L183) includes validation history while the [paper’s description](https://arxiv.org/pdf/2104.10353#page=6) motivates a training-only cutoff. We retained both and did not retune at the earlier origin.

| Predictor | Raw MRR with train + validation | Δ vs 38.27 | Raw MRR with train only | Δ vs 38.27 |
|---|---:|---:|---:|---:|
| Economic frequency fusion | 40.06 ± 0.44 | +1.79 | 38.30 ± 0.34 | +0.03 |
| No added features hybrid | 40.07 ± 0.09 | +1.80 | 38.18 ± 0.07 | −0.09 |
| Shuffled indicators hybrid | 40.02 ± 0.17 | +1.75 | 38.98 ± 0.19 | +0.71 |
| Real indicators hybrid | 40.37 ± 0.28 | +2.10 | 38.99 ± 0.28 | +0.72 |
| Static country ID hybrid | 40.54 ± 0.32 | +2.27 | 39.08 ± 0.23 | +0.81 |

The static country-ID hybrid had the highest raw mean at both cutoffs. It beat the published number by 2.27 and 0.81 points respectively. The economic hybrid scored 40.37 raw MRR with validation history, **2.10** points above the paper. With training history alone the margin fell to **0.72**. Neither comparison substitutes for a controlled ablation on the same code, seeds and data.

## 4. What the 21 trials covered

| Trial | Count | What changed |
|---|---:|---|
| Fast economics | 3 | Trained a new backbone with three monthly series only |
| Static country ID | 3 | Trained a new country lookup backbone and fitted graph memory on it |
| Shuffled country rows | 3 | Fitted graph memory without similarity on the existing shuffled checkpoints |
| Retrieval limit | 3 | Fitted both corrections with 64 slots |
| Local only | 3 | Removed the global correction and refitted the residual |
| Global only | 3 | Removed the local correction and refitted the residual |
| Hybrid | 3 | Selected a recurrence weight on the existing economic memory model and compared it with tuned frequency alone |

The 21 trials are seed-by-configuration comparisons. They include six new backbones, fifteen memory fits including the three paired country fits, and three validation searches that reuse frozen weights. We also evaluated the same mixture rule on nine frozen control pairs. Those diagnostics required no further training.

Runpod executed the training on Secure Cloud RTX 4090s with the `runpod-torch-v280` PyTorch 2.8 image. We used automatic time limits and a shared network volume. After the session pause a replacement 4090 completed the four missing memory fits, resumed fast-only seed 43 and recovered checkpoints from the volume. The saved metrics and selected weights came from checksum-verified archives. The mixture sweeps ran locally. The [reproduction guide](../README.md) describes how to run the study.

## 5. What we can defend

**The hybrid improved the matched baseline but fell short of the research target.** On seed 42 the economic hybrid reached 41.58 versus 39.43 for its own backbone. The earlier 39.23 checkpoint was a reference from a different training run. Neither the seed-42 hybrid nor the three-seed mean reached the original 42.23 target.

**Defer joint end-to-end training.** First test whether the hybrid’s small advantage over tuned frequency fusion survives on unseen dates. Historical counts alone account for much of the gain, and accuracy on new facts still falls. A practical next experiment would reduce the frequency weight for queries with weak historical support and score repeated and unseen facts separately.

In the next study, reserve a fresh time period and test for incremental gains over a model that already includes the same country embedding. Keep the feature source vintages fixed and repeat the permutation control.

The completed scope is historical graph-based actor ranking. GKG news embeddings, a 2025–2026 GDELT sample, LLM question answering, CAMEO root classification and probability calibration remain outside these experiments. These results do not establish a live early-warning capability.
