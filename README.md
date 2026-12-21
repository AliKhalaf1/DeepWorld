# DeepWorld

DeepWorld ranks the missing actor in a future political event given the other actor, event type and date. We tested how much RE-GCN gains from past events, country identity and economic indicators on ICEWS05-15 and ICEWS18.

[Per-seed scores](reports/model_results.csv) · [LaTeX tables](reports/paper_tables.tex) · [Training instructions](reports/reproduction.md) · [Architecture](reports/study.md) · [Economic decoders](reports/exposure.md)

## Main results

On ICEWS05-15, **country ID + graph memory + recurrence** reached **40.54 ± 0.32 raw MRR** and **62.47 ± 0.35 Hits@10** with validation-selected weights. That puts it 2.27 MRR points and 2.54 Hits@10 points above the [published RE-GCN scores](https://arxiv.org/pdf/2104.10353#page=7). Against our own ten-epoch RE-GCN, the MRR gain was 2.63 points. These comparisons use the full test split.

<!-- main -->

**ICEWS05-15 · Validation-selected hybrids · multi-step · raw**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| RE-GCN (Li et al., Table 3) | 38.27 | 27.43 | 43.06 | 59.93 |
| RE-GCN, our ten-epoch baseline | 37.90 ± 0.41 | 27.02 ± 0.45 | 42.95 ± 0.43 | 59.04 ± 0.48 |
| RE-GCN + hybrid | 40.07 ± 0.09 | 28.90 ± 0.22 | 45.55 ± 0.07 | 61.61 ± 0.25 |
| Economics + hybrid | 40.37 ± 0.28 | 29.22 ± 0.25 | 45.77 ± 0.32 | 61.98 ± 0.27 |
| Country ID + hybrid | 40.54 ± 0.32 | 29.28 ± 0.16 | 45.89 ± 0.48 | 62.47 ± 0.35 |

<!-- end main -->

The table uses the validation-selected recurrence weight for every hybrid. The highest observed test MRR was **40.69** at a fixed weight of 0.30 with country ID. We report that sensitivity experiment separately to avoid choosing a weight from test performance. The published score is an external reference. The matched runs below isolate individual changes.

### Which components helped?

Each change is the first configuration minus the second, computed before rounding within each seed. All entries are raw multi-step MRR points on ICEWS05-15. Recurrence and hybrid rows use validation-selected weights.

<!-- paired -->

**ICEWS05-15 · Paired differences in multi-step raw MRR points**

| Paired comparison | Seed 42 | Seed 43 | Seed 44 | Mean change ± SD |
| --- | ---: | ---: | ---: | ---: |
| Graph memory vs plain RE-GCN | +0.92 | +1.51 | +1.71 | +1.38 ± 0.41 |
| Recurrence vs plain RE-GCN | +1.57 | +2.10 | +2.11 | +1.93 ± 0.31 |
| Country ID hybrid vs country ID recurrence | +0.11 | +0.06 | +0.19 | +0.12 ± 0.07 |
| Economic hybrid vs country ID hybrid | -0.28 | -0.29 | +0.06 | -0.17 ± 0.20 |
| Country ID + economics vs country ID, both with memory | -0.21 | -0.07 | +0.43 | +0.05 ± 0.33 |
| Full economic decoder vs frozen RE-GCN | +0.11 | +0.67 | +0.49 | +0.42 ± 0.28 |
| Full economic decoder vs the same decoder with frozen inputs | -0.12 | -0.12 | -0.32 | -0.19 ± 0.12 |

<!-- end paired -->

**Historical counts explained much of the gain.** Recurrence alone improved all three plain RE-GCN seeds. Learned memory added a smaller, consistent improvement when both models already had country ID and recurrence. Earlier [repeated and unseen query results](reports/global_memory_results.md) show a trade-off. Historical counts favored previously observed answers and hurt unseen answers.

**Economic profiles helped in isolation.** Without memory or recurrence, the full economic decoder improved all three seeds. Holding economic inputs at their August 2007 values did even better on all three. This experiment leaves the value of updating the economic indicators unresolved.

## Evaluation protocol

- **Task.** Each fact produces a head and a tail prediction using inverse relations. ICEWS05-15 has 92,318 directed test queries and ICEWS18 has 99,090. Tables report entity ranking over the complete candidate set. Relation prediction is an auxiliary training objective.
- **Metrics.** MRR is mean reciprocal rank × 100. Hits@k is the percentage of queries whose correct answer ranks at most k. Higher is better. Rows show mean ± sample standard deviation across seeds 42, 43 and 44, except published numbers and the labeled one-seed runs. Three seeds quantify training variation on a single split. They provide limited evidence about generalization across time periods.
- **Ranking.** [Li et al., §5.1.2](https://arxiv.org/pdf/2104.10353#page=6) report raw ranks. We use raw ranks for paper comparisons. Time-aware filtered ranks remove other true answers to the same query at the same timestamp during scoring. Filtered tables are expandable below.
- **Forecast history.** Multi-step evaluation freezes observed history at the end of validation. There are no ground-truth or predicted graph updates during the test window. Single-step evaluation adds each observed test day before forecasting the next, corresponding to the paper's “w. GT” row.
- **Cutoff sensitivity.** Our main test uses training plus validation history as in the [released test code](https://github.com/Lee-zix/RE-GCN/blob/master/src/main.py#L175-L183). The paper also describes forecasting from the end of training. On ICEWS05-15 these cutoffs are days 3646 and 3242 respectively, with testing on days 3647–4016. Using only training history reduces the country ID hybrid to **39.08 MRR and 59.89 Hits@10**. The external comparison therefore depends on the history convention.

## Model versions and training settings

| Version | What changes | Training and selection |
|---|---|---|
| RE-GCN | Temporal graph encoder, static actor–word graph, ConvTransE entity decoder and ConvTransR relation decoder | Best single-step raw validation MRR. History of 10 days on ICEWS05-15 and 3 on ICEWS18 |
| Country and economic fusion | A gate adds country context to actor states after each daily time update | Trained jointly with RE-GCN. Either up to 40 epochs with patience 5 or exactly 10 epochs for matched comparisons |
| Graph memory | Two attention heads of width 64 read up to 32 historical neighbors. Local scores adjust retrieved actors and global scores adjust all candidates | Frozen ten-epoch backbone. AdamW, batch 256, dropout 0.1, up to 10 epochs, patience 3 |
| Recurrence | Mix graph probabilities with the empirical distribution of prior answers for the same subject and relation | No new training. Fixed α = 0.30 or per-seed selection on validation |
| Hybrid | Apply recurrence to the memory-corrected scores | Same frozen graph and memory checkpoints as in the matched rows |
| Economic decoder | Add actor-specific national and bilateral scores to frozen RE-GCN logits, with memory and recurrence disabled | AdamW, batch 512, up to 5 epochs, patience 2. The decoder tables give trainable parameter counts |

**Shared backbone.** The [encoder](deepworld/models/regcn.py) has 200-dimensional states, a relation GRU, two graph layers with self-loops, a time gate and a 100-block static layer. Training uses dropout 0.2, Adam with learning rate 0.001, weight decay 0.00001 and gradient clipping at 1. The loss combines entity and relation cross-entropy with weights 0.7 and 0.3, plus a static angular penalty with weight 0.5 and a 10° increment.

**Post-training modules.** Both memory and the economic decoder use 12 training origins and 98,304 directed examples per epoch. AdamW uses learning rate 0.001 and weight decay 0.00001. Filtered multi-step validation MRR selects their checkpoints. Each seed reuses its own frozen backbone. See the [memory design](reports/study.md) and [economic decoder design](reports/exposure.md) for feature definitions, sampling and model equations.

## 1. RE-GCN and economic fusion

The first study used validation-based stopping on both datasets. **Slow** combines nine annual World Bank indicators and three IMF World Economic Outlook series. **Fast** uses monthly inflation, currency depreciation and reserve growth. The [indicator catalogue](configs/indicators.yaml) specifies release lags and transformations. The 64-unit projection receives each value and a missingness flag. **Shuffled** assigns the combined profiles to different countries with one fixed permutation throughout training and testing.

<!-- tables: early/ICEWS05-15/multi/raw early/ICEWS18/multi/raw -->

**ICEWS05-15 · Early stopping · multi-step · raw**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| RE-GCN (Li et al., Table 3) | 38.27 | 27.43 | 43.06 | 59.93 |
| RE-GCN | 37.71 ± 0.06 | 26.73 ± 0.14 | 42.75 ± 0.28 | 58.88 ± 0.30 |
| Slow | 38.01 ± 0.34 | 27.14 ± 0.31 | 42.91 ± 0.48 | 58.94 ± 0.25 |
| Fast | 37.67 ± 0.05 | 26.69 ± 0.09 | 42.86 ± 0.04 | 59.04 ± 0.07 |
| Slow + fast | 38.04 ± 0.24 | 27.09 ± 0.34 | 42.91 ± 0.33 | 59.34 ± 0.40 |
| Shuffled | 37.85 ± 0.12 | 26.88 ± 0.39 | 42.89 ± 0.39 | 59.10 ± 0.23 |

**ICEWS18 · Early stopping · multi-step · raw**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| RE-GCN (Li et al., Table 3) | 27.51 | 17.82 | 31.17 | 46.55 |
| RE-GCN | 27.81 ± 0.15 | 17.96 ± 0.09 | 31.51 ± 0.28 | 47.13 ± 0.23 |
| Slow | 27.80 ± 0.12 | 17.88 ± 0.11 | 31.57 ± 0.18 | 47.26 ± 0.20 |
| Fast | 27.73 ± 0.11 | 17.94 ± 0.11 | 31.35 ± 0.14 | 46.95 ± 0.10 |
| Slow + fast | 27.93 ± 0.03 | 18.06 ± 0.08 | 31.64 ± 0.06 | 47.26 ± 0.10 |
| Shuffled | 27.91 ± 0.08 | 18.03 ± 0.09 | 31.63 ± 0.18 | 47.31 ± 0.12 |

<!-- end tables -->

<details>
<summary>Time-filtered multi-step results</summary>

<!-- tables: early/ICEWS05-15/multi/filtered early/ICEWS18/multi/filtered -->

**ICEWS05-15 · Early stopping · multi-step · filtered**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| RE-GCN | 38.62 ± 0.10 | 28.17 ± 0.09 | 43.25 ± 0.29 | 59.02 ± 0.30 |
| Slow | 38.88 ± 0.35 | 28.52 ± 0.35 | 43.30 ± 0.48 | 59.11 ± 0.26 |
| Fast | 38.54 ± 0.04 | 28.00 ± 0.04 | 43.36 ± 0.06 | 59.19 ± 0.06 |
| Slow + fast | 38.91 ± 0.28 | 28.46 ± 0.38 | 43.36 ± 0.37 | 59.48 ± 0.39 |
| Shuffled | 38.72 ± 0.13 | 28.23 ± 0.42 | 43.41 ± 0.47 | 59.28 ± 0.25 |

**ICEWS18 · Early stopping · multi-step · filtered**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| RE-GCN | 29.06 ± 0.19 | 19.52 ± 0.12 | 32.67 ± 0.30 | 47.63 ± 0.22 |
| Slow | 29.04 ± 0.12 | 19.43 ± 0.14 | 32.69 ± 0.12 | 47.77 ± 0.19 |
| Fast | 28.97 ± 0.12 | 19.49 ± 0.12 | 32.46 ± 0.13 | 47.50 ± 0.08 |
| Slow + fast | 29.20 ± 0.02 | 19.65 ± 0.05 | 32.80 ± 0.04 | 47.80 ± 0.06 |
| Shuffled | 29.16 ± 0.10 | 19.60 ± 0.12 | 32.76 ± 0.15 | 47.82 ± 0.15 |

<!-- end tables -->

</details>

<details>
<summary>Single-step results with daily ground-truth updates, including the published RE-GCN reference</summary>

<!-- tables: early/ICEWS05-15/single/raw early/ICEWS18/single/raw early/ICEWS05-15/single/filtered early/ICEWS18/single/filtered -->

**ICEWS05-15 · Early stopping · single-step · raw**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| RE-GCN (Li et al., Table 3) | 46.41 | 35.17 | 52.76 | 67.64 |
| RE-GCN | 46.66 ± 0.16 | 35.21 ± 0.05 | 53.17 ± 0.36 | 68.20 ± 0.24 |
| Slow | 46.93 ± 0.07 | 35.50 ± 0.10 | 53.24 ± 0.08 | 68.63 ± 0.08 |
| Fast | 46.81 ± 0.11 | 35.33 ± 0.19 | 53.31 ± 0.08 | 68.40 ± 0.04 |
| Slow + fast | 46.92 ± 0.13 | 35.41 ± 0.14 | 53.36 ± 0.14 | 68.69 ± 0.07 |
| Shuffled | 46.85 ± 0.05 | 35.38 ± 0.02 | 53.28 ± 0.16 | 68.40 ± 0.05 |

**ICEWS18 · Early stopping · single-step · raw**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| RE-GCN (Li et al., Table 3) | 30.55 | 20.00 | 34.73 | 51.46 |
| RE-GCN | 31.00 ± 0.13 | 20.38 ± 0.19 | 35.32 ± 0.09 | 51.88 ± 0.10 |
| Slow | 31.03 ± 0.05 | 20.34 ± 0.05 | 35.35 ± 0.10 | 52.12 ± 0.03 |
| Fast | 30.99 ± 0.13 | 20.38 ± 0.13 | 35.28 ± 0.12 | 51.89 ± 0.17 |
| Slow + fast | 31.01 ± 0.04 | 20.38 ± 0.09 | 35.24 ± 0.05 | 52.06 ± 0.06 |
| Shuffled | 31.06 ± 0.03 | 20.40 ± 0.04 | 35.39 ± 0.08 | 52.14 ± 0.07 |

**ICEWS05-15 · Early stopping · single-step · filtered**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| RE-GCN | 47.91 ± 0.19 | 37.18 ± 0.12 | 53.79 ± 0.38 | 68.37 ± 0.25 |
| Slow | 48.17 ± 0.06 | 37.46 ± 0.07 | 53.89 ± 0.05 | 68.82 ± 0.04 |
| Fast | 48.09 ± 0.13 | 37.36 ± 0.21 | 53.94 ± 0.07 | 68.57 ± 0.04 |
| Slow + fast | 48.16 ± 0.15 | 37.35 ± 0.19 | 54.03 ± 0.13 | 68.88 ± 0.07 |
| Shuffled | 48.11 ± 0.06 | 37.36 ± 0.01 | 53.91 ± 0.18 | 68.58 ± 0.04 |

**ICEWS18 · Early stopping · single-step · filtered**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| RE-GCN | 32.56 ± 0.13 | 22.37 ± 0.20 | 36.67 ± 0.13 | 52.48 ± 0.13 |
| Slow | 32.59 ± 0.05 | 22.31 ± 0.04 | 36.70 ± 0.09 | 52.76 ± 0.02 |
| Fast | 32.56 ± 0.13 | 22.38 ± 0.13 | 36.62 ± 0.14 | 52.50 ± 0.16 |
| Slow + fast | 32.59 ± 0.03 | 22.41 ± 0.06 | 36.59 ± 0.04 | 52.66 ± 0.05 |
| Shuffled | 32.63 ± 0.05 | 22.41 ± 0.06 | 36.74 ± 0.07 | 52.73 ± 0.05 |

<!-- end tables -->

</details>

<details>
<summary>Diagnostic runs with countries shuffled only at test time</summary>

These runs reuse a model trained with correctly assigned profiles and change the assignments at inference. The shuffled training control above fits a separate model.

<!-- tables: permuted/ICEWS05-15/multi/raw permuted/ICEWS18/multi/raw permuted/ICEWS05-15/multi/filtered permuted/ICEWS18/multi/filtered permuted/ICEWS05-15/single/raw permuted/ICEWS18/single/raw permuted/ICEWS05-15/single/filtered permuted/ICEWS18/single/filtered -->

**ICEWS05-15 · Country assignments shuffled only at test · multi-step · raw**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| Slow | 34.79 ± 0.07 | 24.89 ± 0.11 | 38.99 ± 0.23 | 53.91 ± 0.35 |
| Fast | 37.62 ± 0.19 | 26.63 ± 0.14 | 42.77 ± 0.35 | 58.89 ± 0.16 |
| Slow + fast | 35.33 ± 0.30 | 25.30 ± 0.28 | 39.67 ± 0.57 | 54.57 ± 0.44 |

**ICEWS18 · Country assignments shuffled only at test · multi-step · raw**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| Slow | 26.87 ± 0.19 | 17.24 ± 0.17 | 30.50 ± 0.23 | 45.75 ± 0.40 |
| Fast | 27.55 ± 0.06 | 17.84 ± 0.02 | 31.16 ± 0.14 | 46.57 ± 0.11 |
| Slow + fast | 26.99 ± 0.03 | 17.39 ± 0.09 | 30.63 ± 0.01 | 45.88 ± 0.23 |

**ICEWS05-15 · Country assignments shuffled only at test · multi-step · filtered**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| Slow | 35.56 ± 0.07 | 26.13 ± 0.10 | 39.33 ± 0.26 | 54.05 ± 0.35 |
| Fast | 38.52 ± 0.20 | 28.03 ± 0.15 | 43.26 ± 0.34 | 59.05 ± 0.14 |
| Slow + fast | 36.13 ± 0.31 | 26.57 ± 0.26 | 40.09 ± 0.61 | 54.75 ± 0.44 |

**ICEWS18 · Country assignments shuffled only at test · multi-step · filtered**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| Slow | 28.03 ± 0.20 | 18.69 ± 0.19 | 31.58 ± 0.23 | 46.25 ± 0.39 |
| Fast | 28.77 ± 0.07 | 19.38 ± 0.06 | 32.25 ± 0.08 | 47.11 ± 0.07 |
| Slow + fast | 28.17 ± 0.02 | 18.88 ± 0.10 | 31.73 ± 0.04 | 46.37 ± 0.22 |

**ICEWS05-15 · Country assignments shuffled only at test · single-step · raw**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| Slow | 43.75 ± 0.20 | 33.09 ± 0.25 | 49.56 ± 0.25 | 63.68 ± 0.21 |
| Fast | 46.57 ± 0.13 | 35.13 ± 0.16 | 53.08 ± 0.16 | 68.00 ± 0.04 |
| Slow + fast | 44.09 ± 0.20 | 33.34 ± 0.20 | 49.98 ± 0.25 | 64.20 ± 0.17 |

**ICEWS18 · Country assignments shuffled only at test · single-step · raw**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| Slow | 30.10 ± 0.11 | 19.68 ± 0.10 | 34.30 ± 0.15 | 50.68 ± 0.28 |
| Fast | 30.83 ± 0.05 | 20.25 ± 0.03 | 35.13 ± 0.08 | 51.62 ± 0.11 |
| Slow + fast | 30.07 ± 0.04 | 19.70 ± 0.07 | 34.24 ± 0.06 | 50.56 ± 0.24 |

**ICEWS05-15 · Country assignments shuffled only at test · single-step · filtered**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| Slow | 44.90 ± 0.19 | 34.92 ± 0.24 | 50.06 ± 0.25 | 63.85 ± 0.23 |
| Fast | 47.85 ± 0.14 | 37.16 ± 0.18 | 53.69 ± 0.15 | 68.18 ± 0.05 |
| Slow + fast | 45.27 ± 0.20 | 35.19 ± 0.20 | 50.57 ± 0.27 | 64.36 ± 0.17 |

**ICEWS18 · Country assignments shuffled only at test · single-step · filtered**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| Slow | 31.56 ± 0.12 | 21.54 ± 0.09 | 35.59 ± 0.17 | 51.29 ± 0.27 |
| Fast | 32.39 ± 0.05 | 22.24 ± 0.04 | 36.43 ± 0.10 | 52.20 ± 0.11 |
| Slow + fast | 31.55 ± 0.03 | 21.59 ± 0.05 | 35.52 ± 0.06 | 51.15 ± 0.22 |

<!-- end tables -->

</details>

## 2. Matched backbones and graph memory

Each ICEWS05-15 backbone received exactly 32,420 optimizer updates over ten epochs. **Economics** uses slow and fast inputs. **Country ID** uses a learned 64-dimensional country lookup. The joint control adds an indicator projection to the lookup. **Backbone** means the encoder and its original decoder. Each graph memory uses the same checkpoint as the corresponding backbone row.

<!-- tables: matched/ICEWS05-15/multi/raw -->

**ICEWS05-15 · Ten-epoch backbones and graph memory · multi-step · raw**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| RE-GCN / Backbone | 37.90 ± 0.41 | 27.02 ± 0.45 | 42.95 ± 0.43 | 59.04 ± 0.48 |
| RE-GCN / Graph memory | 39.28 ± 0.10 | 28.25 ± 0.22 | 44.65 ± 0.19 | 60.57 ± 0.32 |
| Country ID / Backbone | 38.49 ± 0.50 | 27.46 ± 0.47 | 43.55 ± 0.73 | 59.73 ± 0.34 |
| Country ID / Graph memory | 40.06 ± 0.45 | 28.90 ± 0.34 | 45.45 ± 0.59 | 61.75 ± 0.35 |
| Shuffled / Backbone | 37.95 ± 0.20 | 27.02 ± 0.11 | 43.08 ± 0.34 | 59.08 ± 0.38 |
| Shuffled / Graph memory | 39.36 ± 0.15 | 28.31 ± 0.15 | 44.56 ± 0.29 | 60.72 ± 0.37 |
| Economics / Backbone | 38.10 ± 0.40 | 27.33 ± 0.31 | 42.90 ± 0.64 | 59.08 ± 0.55 |
| Economics / Graph memory | 39.81 ± 0.36 | 28.74 ± 0.32 | 45.11 ± 0.43 | 61.20 ± 0.26 |
| Country ID + economics / Backbone | 38.22 ± 0.34 | 27.31 ± 0.39 | 43.06 ± 0.51 | 59.30 ± 0.04 |
| Country ID + economics / Graph memory | 40.11 ± 0.35 | 29.02 ± 0.49 | 45.39 ± 0.20 | 61.57 ± 0.21 |

<!-- end tables -->

The memory ablations change one part of the 32-slot graph memory. The first three use the economic backbone. Economic memory adds two inputs to the retrieval scorer, indicator similarity and a coverage flag. The shuffled version applies the same permutation to economic fusion and memory.

<!-- tables: memory/ICEWS05-15/multi/raw -->

**ICEWS05-15 · Memory ablations · multi-step · raw**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| Economics / 64 slots | 39.83 ± 0.49 | 28.80 ± 0.47 | 45.20 ± 0.43 | 61.09 ± 0.72 |
| Economics / Local only | 39.90 ± 0.50 | 28.81 ± 0.52 | 45.20 ± 0.59 | 61.21 ± 0.57 |
| Economics / Global only | 38.76 ± 0.37 | 27.90 ± 0.33 | 43.74 ± 0.44 | 59.82 ± 0.15 |
| Economics / Economic memory | 39.74 ± 0.48 | 28.69 ± 0.47 | 44.98 ± 0.51 | 61.02 ± 0.36 |
| Shuffled / Economic memory | 39.49 ± 0.42 | 28.46 ± 0.55 | 44.78 ± 0.43 | 60.77 ± 0.19 |

<!-- end tables -->

<details>
<summary>Time-filtered backbone and memory results</summary>

<!-- tables: matched/ICEWS05-15/multi/filtered memory/ICEWS05-15/multi/filtered -->

**ICEWS05-15 · Ten-epoch backbones and graph memory · multi-step · filtered**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| RE-GCN / Backbone | 38.80 ± 0.42 | 28.41 ± 0.45 | 43.40 ± 0.43 | 59.23 ± 0.46 |
| RE-GCN / Graph memory | 40.22 ± 0.11 | 29.72 ± 0.24 | 45.10 ± 0.21 | 60.75 ± 0.35 |
| Country ID / Backbone | 39.39 ± 0.52 | 28.87 ± 0.48 | 44.06 ± 0.68 | 59.90 ± 0.35 |
| Country ID / Graph memory | 41.00 ± 0.47 | 30.38 ± 0.37 | 45.89 ± 0.57 | 61.94 ± 0.34 |
| Shuffled / Backbone | 38.84 ± 0.21 | 28.42 ± 0.15 | 43.51 ± 0.34 | 59.24 ± 0.35 |
| Shuffled / Graph memory | 40.30 ± 0.19 | 29.79 ± 0.22 | 45.04 ± 0.24 | 60.92 ± 0.31 |
| Economics / Backbone | 38.98 ± 0.43 | 28.74 ± 0.37 | 43.37 ± 0.68 | 59.24 ± 0.55 |
| Economics / Graph memory | 40.76 ± 0.36 | 30.26 ± 0.32 | 45.52 ± 0.41 | 61.41 ± 0.29 |
| Country ID + economics / Backbone | 39.09 ± 0.33 | 28.67 ± 0.35 | 43.55 ± 0.53 | 59.48 ± 0.04 |
| Country ID + economics / Graph memory | 41.06 ± 0.36 | 30.55 ± 0.51 | 45.86 ± 0.15 | 61.74 ± 0.20 |

**ICEWS05-15 · Memory ablations · multi-step · filtered**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| Economics / 64 slots | 40.77 ± 0.51 | 30.27 ± 0.49 | 45.64 ± 0.41 | 61.26 ± 0.71 |
| Economics / Local only | 40.85 ± 0.51 | 30.34 ± 0.51 | 45.64 ± 0.64 | 61.37 ± 0.57 |
| Economics / Global only | 39.67 ± 0.38 | 29.32 ± 0.35 | 44.21 ± 0.49 | 59.98 ± 0.16 |
| Economics / Economic memory | 40.68 ± 0.49 | 30.21 ± 0.49 | 45.38 ± 0.54 | 61.22 ± 0.39 |
| Shuffled / Economic memory | 40.44 ± 0.46 | 29.96 ± 0.65 | 45.21 ± 0.41 | 60.95 ± 0.17 |

<!-- end tables -->

</details>

## 3. Recurrence and hybrid predictions

For a query with historical answers, the model uses **(1 − α) × model probability + α × historical answer frequency**. Without a match, the model keeps its original distribution. The recurrence rows start from the backbone. The hybrid rows start from graph memory. The [evaluation script](scripts/evaluate_hybrid.py) selects α independently for each predictor and seed by maximizing filtered validation MRR over 0, 0.05, 0.10, 0.20, 0.30, 0.40 and 0.50.

<!-- tables: selected/ICEWS05-15/multi/raw fixed/ICEWS05-15/multi/raw -->

**ICEWS05-15 · Validation-selected recurrence weights · multi-step · raw**

| Configuration | α (42 / 43 / 44) | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RE-GCN / Recurrence | 0.30 / 0.50 / 0.40 | 39.83 ± 0.10 | 28.77 ± 0.03 | 45.17 ± 0.23 | 61.37 ± 0.31 |
| RE-GCN / Hybrid | 0.10 / 0.20 / 0.20 | 40.07 ± 0.09 | 28.90 ± 0.22 | 45.55 ± 0.07 | 61.61 ± 0.25 |
| Country ID / Recurrence | 0.40 / 0.50 / 0.40 | 40.42 ± 0.33 | 29.27 ± 0.31 | 45.64 ± 0.51 | 62.13 ± 0.23 |
| Country ID / Hybrid | 0.10 / 0.10 / 0.10 | 40.54 ± 0.32 | 29.28 ± 0.16 | 45.89 ± 0.48 | 62.47 ± 0.35 |
| Shuffled / Recurrence | 0.50 / 0.40 / 0.50 | 40.06 ± 0.17 | 29.03 ± 0.13 | 45.25 ± 0.29 | 61.46 ± 0.21 |
| Shuffled / Hybrid | 0.10 / 0.10 / 0.10 | 40.02 ± 0.17 | 28.85 ± 0.14 | 45.31 ± 0.20 | 61.61 ± 0.31 |
| Economics / Recurrence | 0.50 / 0.30 / 0.40 | 40.06 ± 0.44 | 29.09 ± 0.39 | 45.14 ± 0.58 | 61.50 ± 0.29 |
| Economics / Hybrid | 0.10 / 0.10 / 0.10 | 40.37 ± 0.28 | 29.22 ± 0.25 | 45.77 ± 0.32 | 61.98 ± 0.27 |

**ICEWS05-15 · Fixed recurrence weight of 0.30 · multi-step · raw**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| RE-GCN / Recurrence | 39.67 ± 0.25 | 28.52 ± 0.24 | 44.98 ± 0.41 | 61.42 ± 0.28 |
| RE-GCN / Hybrid | 40.22 ± 0.12 | 29.17 ± 0.19 | 45.56 ± 0.08 | 61.51 ± 0.29 |
| Country ID / Recurrence | 40.18 ± 0.41 | 28.91 ± 0.44 | 45.51 ± 0.46 | 62.12 ± 0.27 |
| Country ID / Hybrid | 40.69 ± 0.26 | 29.47 ± 0.15 | 46.03 ± 0.34 | 62.49 ± 0.39 |
| Shuffled / Recurrence | 39.76 ± 0.08 | 28.64 ± 0.03 | 44.91 ± 0.22 | 61.45 ± 0.28 |
| Shuffled / Hybrid | 40.32 ± 0.13 | 29.20 ± 0.10 | 45.65 ± 0.19 | 61.77 ± 0.22 |
| Economics / Recurrence | 39.90 ± 0.27 | 28.88 ± 0.14 | 45.02 ± 0.48 | 61.44 ± 0.24 |
| Economics / Hybrid | 40.57 ± 0.22 | 29.48 ± 0.19 | 45.96 ± 0.23 | 61.89 ± 0.33 |

<!-- end tables -->

<details>
<summary>Time-filtered recurrence and hybrid results</summary>

<!-- tables: selected/ICEWS05-15/multi/filtered fixed/ICEWS05-15/multi/filtered -->

**ICEWS05-15 · Validation-selected recurrence weights · multi-step · filtered**

| Configuration | α (42 / 43 / 44) | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RE-GCN / Recurrence | 0.30 / 0.50 / 0.40 | 40.76 ± 0.11 | 30.22 ± 0.03 | 45.67 ± 0.24 | 61.54 ± 0.31 |
| RE-GCN / Hybrid | 0.10 / 0.20 / 0.20 | 41.02 ± 0.11 | 30.39 ± 0.28 | 45.99 ± 0.10 | 61.78 ± 0.26 |
| Country ID / Recurrence | 0.40 / 0.50 / 0.40 | 41.35 ± 0.34 | 30.73 ± 0.29 | 46.16 ± 0.55 | 62.30 ± 0.28 |
| Country ID / Hybrid | 0.10 / 0.10 / 0.10 | 41.48 ± 0.34 | 30.77 ± 0.19 | 46.36 ± 0.47 | 62.65 ± 0.36 |
| Shuffled / Recurrence | 0.50 / 0.40 / 0.50 | 41.00 ± 0.19 | 30.49 ± 0.18 | 45.78 ± 0.26 | 61.60 ± 0.19 |
| Shuffled / Hybrid | 0.10 / 0.10 / 0.10 | 40.97 ± 0.20 | 30.36 ± 0.21 | 45.77 ± 0.17 | 61.82 ± 0.27 |
| Economics / Recurrence | 0.50 / 0.30 / 0.40 | 40.97 ± 0.47 | 30.52 ± 0.42 | 45.66 ± 0.67 | 61.64 ± 0.28 |
| Economics / Hybrid | 0.10 / 0.10 / 0.10 | 41.33 ± 0.28 | 30.75 ± 0.25 | 46.18 ± 0.31 | 62.17 ± 0.27 |

**ICEWS05-15 · Fixed recurrence weight of 0.30 · multi-step · filtered**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| RE-GCN / Recurrence | 40.59 ± 0.26 | 29.96 ± 0.23 | 45.53 ± 0.38 | 61.56 ± 0.29 |
| RE-GCN / Hybrid | 41.17 ± 0.12 | 30.68 ± 0.22 | 46.03 ± 0.12 | 61.69 ± 0.32 |
| Country ID / Recurrence | 41.13 ± 0.44 | 30.38 ± 0.48 | 46.05 ± 0.47 | 62.27 ± 0.29 |
| Country ID / Hybrid | 41.64 ± 0.27 | 30.97 ± 0.16 | 46.52 ± 0.36 | 62.65 ± 0.43 |
| Shuffled / Recurrence | 40.69 ± 0.09 | 30.09 ± 0.04 | 45.45 ± 0.20 | 61.59 ± 0.26 |
| Shuffled / Hybrid | 41.28 ± 0.15 | 30.73 ± 0.12 | 46.10 ± 0.19 | 61.93 ± 0.20 |
| Economics / Recurrence | 40.80 ± 0.29 | 30.29 ± 0.16 | 45.54 ± 0.56 | 61.60 ± 0.25 |
| Economics / Hybrid | 41.54 ± 0.22 | 31.01 ± 0.18 | 46.39 ± 0.23 | 62.06 ± 0.33 |

<!-- end tables -->

</details>

## 4. Economic decoders without memory or recurrence

The frozen graph and entity decoder are identical within each seed. Current national features use the latest available reading. The GRU reads that observation and eleven preceding month-ends, including missing flags and changes. An actor gate uses each actor's embedding and inferred role. The 16 bilateral inputs cover directional trade shares, aid dependence, relative GDP and shared commodity exposure. The full decoder sums the gated GRU and bilateral corrections.

**Frozen inputs** reuse day 956 (15 August 2007) at every forecast origin. **Current inputs** use data visible at each origin. **Shuffled inputs** permute national data and both axes of the bilateral table while keeping explicit country IDs intact. The decoder's ID lookup has 32 dimensions. See [data sources and limitations](reports/exposure.md) for reporting lags, data revisions and the coverage of actor roles.

<!-- tables: decoder/ICEWS05-15/multi/raw -->

**ICEWS05-15 · Economic decoders on frozen RE-GCN · multi-step · raw**

| Configuration | Added parameters | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen RE-GCN | 0 | 37.90 ± 0.41 | 27.02 ± 0.45 | 42.95 ± 0.43 | 59.04 ± 0.48 |
| Current indicators + actor gate | 22,688 | 38.04 ± 0.31 | 27.10 ± 0.40 | 43.20 ± 0.31 | 59.20 ± 0.26 |
| 12-month GRU | 22,496 | 37.85 ± 0.34 | 26.88 ± 0.33 | 42.91 ± 0.40 | 59.16 ± 0.38 |
| 12-month GRU + actor gate | 29,280 | 38.25 ± 0.05 | 27.36 ± 0.14 | 43.31 ± 0.19 | 59.59 ± 0.22 |
| Trade dependence | 13,096 | 37.98 ± 0.34 | 26.93 ± 0.36 | 43.07 ± 0.34 | 59.27 ± 0.35 |
| Aid dependence | 12,964 | 37.90 ± 0.40 | 27.00 ± 0.42 | 42.94 ± 0.36 | 59.00 ± 0.53 |
| Relative GDP and shared price exposure | 12,964 | 38.05 ± 0.34 | 27.08 ± 0.38 | 43.14 ± 0.33 | 59.29 ± 0.38 |
| All bilateral features | 13,360 | 38.07 ± 0.29 | 27.12 ± 0.32 | 43.12 ± 0.35 | 59.34 ± 0.29 |
| GRU + actor gate + bilateral | 29,808 | 38.33 ± 0.17 | 27.45 ± 0.12 | 43.41 ± 0.29 | 59.56 ± 0.17 |
| Country ID + actor gate | 29,024 | 38.01 ± 0.38 | 27.03 ± 0.40 | 43.22 ± 0.49 | 59.15 ± 0.30 |
| Country ID + full economics | 37,136 | 38.13 ± 0.34 | 27.25 ± 0.38 | 43.14 ± 0.41 | 59.29 ± 0.36 |
| Country ID + frozen economics | 37,136 | 38.17 ± 0.37 | 27.25 ± 0.36 | 43.20 ± 0.53 | 59.35 ± 0.43 |
| Country ID + shuffled economics | 37,136 | 38.07 ± 0.26 | 27.19 ± 0.30 | 43.11 ± 0.27 | 59.14 ± 0.19 |
| Frozen bilateral features | 13,360 | 38.00 ± 0.26 | 27.06 ± 0.24 | 42.95 ± 0.31 | 59.29 ± 0.38 |
| Shuffled bilateral features | 13,360 | 37.94 ± 0.39 | 27.03 ± 0.40 | 43.01 ± 0.37 | 59.18 ± 0.42 |
| Full economics, frozen | 29,808 | 38.51 ± 0.08 | 27.66 ± 0.08 | 43.69 ± 0.07 | 59.63 ± 0.12 |
| Full economics, shuffled | 29,808 | 38.06 ± 0.27 | 27.20 ± 0.20 | 43.06 ± 0.47 | 59.24 ± 0.45 |
| Frozen national + current bilateral | 29,808 | 38.41 ± 0.09 | 27.45 ± 0.11 | 43.56 ± 0.15 | 59.62 ± 0.10 |
| Current national + frozen bilateral | 29,808 | 38.43 ± 0.08 | 27.56 ± 0.10 | 43.48 ± 0.23 | 59.67 ± 0.08 |

<!-- end tables -->

<details>
<summary>Time-filtered economic decoder results</summary>

<!-- tables: decoder/ICEWS05-15/multi/filtered -->

**ICEWS05-15 · Economic decoders on frozen RE-GCN · multi-step · filtered**

| Configuration | Added parameters | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen RE-GCN | 0 | 38.80 ± 0.42 | 28.41 ± 0.45 | 43.40 ± 0.43 | 59.23 ± 0.46 |
| Current indicators + actor gate | 22,688 | 38.94 ± 0.32 | 28.51 ± 0.41 | 43.68 ± 0.28 | 59.41 ± 0.28 |
| 12-month GRU | 22,496 | 38.75 ± 0.37 | 28.28 ± 0.38 | 43.37 ± 0.39 | 59.33 ± 0.36 |
| 12-month GRU + actor gate | 29,280 | 39.16 ± 0.04 | 28.78 ± 0.10 | 43.80 ± 0.24 | 59.77 ± 0.17 |
| Trade dependence | 13,096 | 38.88 ± 0.35 | 28.37 ± 0.36 | 43.55 ± 0.38 | 59.46 ± 0.34 |
| Aid dependence | 12,964 | 38.80 ± 0.41 | 28.40 ± 0.43 | 43.40 ± 0.38 | 59.18 ± 0.49 |
| Relative GDP and shared price exposure | 12,964 | 38.95 ± 0.36 | 28.49 ± 0.40 | 43.62 ± 0.37 | 59.48 ± 0.35 |
| All bilateral features | 13,360 | 38.98 ± 0.32 | 28.57 ± 0.38 | 43.58 ± 0.38 | 59.50 ± 0.27 |
| GRU + actor gate + bilateral | 29,808 | 39.23 ± 0.19 | 28.85 ± 0.15 | 43.90 ± 0.27 | 59.74 ± 0.17 |
| Country ID + actor gate | 29,024 | 38.90 ± 0.40 | 28.41 ± 0.44 | 43.73 ± 0.54 | 59.35 ± 0.29 |
| Country ID + full economics | 37,136 | 39.02 ± 0.38 | 28.63 ± 0.45 | 43.65 ± 0.38 | 59.48 ± 0.33 |
| Country ID + frozen economics | 37,136 | 39.06 ± 0.40 | 28.64 ± 0.42 | 43.68 ± 0.57 | 59.53 ± 0.42 |
| Country ID + shuffled economics | 37,136 | 38.96 ± 0.27 | 28.58 ± 0.31 | 43.63 ± 0.28 | 59.34 ± 0.20 |
| Frozen bilateral features | 13,360 | 38.90 ± 0.29 | 28.47 ± 0.29 | 43.41 ± 0.35 | 59.46 ± 0.35 |
| Shuffled bilateral features | 13,360 | 38.84 ± 0.42 | 28.43 ± 0.44 | 43.47 ± 0.38 | 59.37 ± 0.41 |
| Full economics, frozen | 29,808 | 39.43 ± 0.09 | 29.08 ± 0.09 | 44.17 ± 0.09 | 59.79 ± 0.08 |
| Full economics, shuffled | 29,808 | 38.94 ± 0.30 | 28.55 ± 0.22 | 43.52 ± 0.49 | 59.42 ± 0.42 |
| Frozen national + current bilateral | 29,808 | 39.32 ± 0.11 | 28.86 ± 0.13 | 44.06 ± 0.18 | 59.80 ± 0.04 |
| Current national + frozen bilateral | 29,808 | 39.34 ± 0.09 | 28.97 ± 0.11 | 43.97 ± 0.22 | 59.85 ± 0.02 |

<!-- end tables -->

</details>

## 5. Sensitivity and preliminary runs

<details>
<summary>Training history only, with the same test queries and selected checkpoints</summary>

This earlier forecast origin excludes validation events from the observed graph, retrieval index and historical counts. Validation still selects the models and weights. The two recurrence blocks use different weight rules. Only fixed recurrence has filtered results at this cutoff.

<!-- tables: cutoff/ICEWS05-15/train/raw selected/ICEWS05-15/train/raw cutoff/ICEWS05-15/train/filtered -->

**ICEWS05-15 · Earlier history cutoff · multi-step, training history only · raw**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| RE-GCN / Backbone | 36.82 ± 0.37 | 26.30 ± 0.37 | 41.72 ± 0.47 | 57.24 ± 0.31 |
| RE-GCN / Graph memory | 38.02 ± 0.12 | 27.41 ± 0.26 | 43.11 ± 0.12 | 58.31 ± 0.22 |
| RE-GCN / Recurrence (0.30) | 37.64 ± 0.31 | 27.12 ± 0.39 | 42.56 ± 0.31 | 58.01 ± 0.28 |
| Economics / Backbone | 37.44 ± 0.39 | 26.69 ± 0.51 | 42.51 ± 0.25 | 58.03 ± 0.41 |
| Economics / Graph memory | 38.87 ± 0.31 | 28.02 ± 0.25 | 44.18 ± 0.41 | 59.53 ± 0.49 |
| Economics / Economic memory | 38.83 ± 0.34 | 27.98 ± 0.35 | 44.24 ± 0.33 | 59.44 ± 0.49 |
| Economics / Recurrence (0.30) | 38.31 ± 0.36 | 27.70 ± 0.40 | 43.27 ± 0.24 | 58.87 ± 0.35 |
| Shuffled / Backbone | 37.44 ± 0.27 | 26.78 ± 0.18 | 42.47 ± 0.38 | 58.03 ± 0.37 |
| Shuffled / Economic memory | 38.70 ± 0.28 | 27.95 ± 0.39 | 43.84 ± 0.22 | 59.34 ± 0.23 |
| Shuffled / Recurrence (0.30) | 38.29 ± 0.15 | 27.68 ± 0.12 | 43.24 ± 0.19 | 58.87 ± 0.28 |

**ICEWS05-15 · Validation-selected recurrence weights · multi-step, training history only · raw**

| Configuration | α (42 / 43 / 44) | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RE-GCN / Recurrence | 0.30 / 0.50 / 0.40 | 37.62 ± 0.30 | 27.12 ± 0.34 | 42.55 ± 0.32 | 57.93 ± 0.26 |
| RE-GCN / Hybrid | 0.10 / 0.20 / 0.20 | 38.18 ± 0.07 | 27.62 ± 0.18 | 43.18 ± 0.06 | 58.36 ± 0.16 |
| Country ID / Recurrence | 0.40 / 0.50 / 0.40 | 38.41 ± 0.27 | 27.73 ± 0.27 | 43.30 ± 0.35 | 59.13 ± 0.21 |
| Country ID / Hybrid | 0.10 / 0.10 / 0.10 | 39.08 ± 0.23 | 28.29 ± 0.31 | 44.20 ± 0.13 | 59.89 ± 0.05 |
| Shuffled / Recurrence | 0.50 / 0.40 / 0.50 | 38.21 ± 0.06 | 27.59 ± 0.07 | 43.12 ± 0.17 | 58.87 ± 0.24 |
| Shuffled / Hybrid | 0.10 / 0.10 / 0.10 | 38.98 ± 0.19 | 28.30 ± 0.35 | 44.07 ± 0.21 | 59.43 ± 0.29 |
| Economics / Recurrence | 0.50 / 0.30 / 0.40 | 38.30 ± 0.34 | 27.68 ± 0.42 | 43.30 ± 0.21 | 58.76 ± 0.24 |
| Economics / Hybrid | 0.10 / 0.10 / 0.10 | 38.99 ± 0.28 | 28.21 ± 0.22 | 44.16 ± 0.38 | 59.60 ± 0.46 |

**ICEWS05-15 · Earlier history cutoff · multi-step, training history only · filtered**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| RE-GCN / Recurrence (0.30) | 38.53 ± 0.30 | 28.51 ± 0.36 | 43.02 ± 0.35 | 58.15 ± 0.28 |
| Economics / Recurrence (0.30) | 39.21 ± 0.34 | 29.09 ± 0.35 | 43.77 ± 0.27 | 59.03 ± 0.36 |
| Shuffled / Recurrence (0.30) | 39.17 ± 0.16 | 29.06 ± 0.12 | 43.75 ± 0.17 | 59.01 ± 0.29 |

<!-- end tables -->

</details>

<details>
<summary>One-seed results excluded from the three-seed comparisons</summary>

The separate ICEWS18 baseline used seed 43 and a 40-epoch budget without early stopping. The ICEWS05-15 pilot used seed 42 and an economic backbone trained for one epoch. These values have no across-seed uncertainty estimate.

<!-- tables: legacy/ICEWS18/multi/raw legacy/ICEWS18/multi/filtered legacy/ICEWS18/single/raw legacy/ICEWS18/single/filtered pilot/ICEWS05-15/multi/raw pilot/ICEWS05-15/multi/filtered pilot/ICEWS05-15/train/raw -->

**ICEWS18 · Separate 40-epoch baseline · multi-step · raw**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| RE-GCN | 27.66 | 17.94 | 31.19 | 46.96 |

**ICEWS18 · Separate 40-epoch baseline · multi-step · filtered**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| RE-GCN | 28.88 | 19.46 | 32.31 | 47.50 |

**ICEWS18 · Separate 40-epoch baseline · single-step · raw**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| RE-GCN | 30.91 | 20.30 | 35.16 | 51.75 |

**ICEWS18 · Separate 40-epoch baseline · single-step · filtered**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| RE-GCN | 32.45 | 22.28 | 36.51 | 52.37 |

**ICEWS05-15 · One-epoch pilot · multi-step · raw**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| Economics | 35.00 | 24.57 | 39.01 | 55.51 |
| Economics + recurrence | 38.57 | 27.73 | 43.25 | 59.86 |
| Economics + learned memory | 40.16 | 28.93 | 45.80 | 61.98 |

**ICEWS05-15 · One-epoch pilot · multi-step · filtered**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| Economics | 35.81 | 25.85 | 39.39 | 55.64 |
| Economics + recurrence | 39.47 | 29.17 | 43.76 | 60.04 |
| Economics + learned memory | 41.16 | 30.53 | 46.30 | 62.13 |

**ICEWS05-15 · One-epoch pilot · multi-step, training history only · raw**

| Configuration | MRR | Hits@1 | Hits@3 | Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| Economics | 35.01 | 24.81 | 39.29 | 54.97 |
| Economics + recurrence | 37.27 | 26.96 | 41.69 | 57.47 |
| Economics + learned memory | 38.51 | 27.89 | 43.60 | 59.12 |

<!-- end tables -->

</details>

## Reproducibility and artifacts

Run these commands from the repository root with Python 3.12. Checking or rebuilding the paper tables uses only the standard library.

```sh
python -X utf8 scripts/paper_results.py --check
python -X utf8 scripts/paper_results.py
```

- [Per-seed CSV](reports/model_results.csv) contains scores on the 0–100 scale, model configuration, query count, recurrence weight where relevant and source path. The [LaTeX tables](reports/paper_tables.tex) require `graphicx`.
- [Reproduction instructions](reports/reproduction.md) cover installation, training, checkpoint replay and tests. The ICEWS05-15 fast-only seed 43 resumed after 11 epochs with restored optimizer state and a fresh dropout stream.
- [Run records](runs/) and [Kaggle records](kaggle_out/) contain configurations, training histories and evaluation outputs. [Processed features](datasets/features/) and [input hashes](reports/input_manifest.csv) identify the model inputs. Raw downloads, checkpoints and optimizer states stay local. Interrupted attempts are excluded.
- [Earlier memory presentation](reports/DeepWorld.pptx), [country ID control](reports/country_econ.md) and [decoder subgroup results](reports/exposure_groups.csv) provide further breakdowns. The experiments reuse one test split per dataset, and some economic sources contain subsequent revisions. Treat small differences as exploratory.

## Reference

Zixuan Li, Xiaolong Jin, Wei Li, Saiping Guan, Jiafeng Guo, Huawei Shen, Yuanzhuo Wang and Xueqi Cheng (2021). [Temporal Knowledge Graph Reasoning Based on Evolutional Representation Learning](https://arxiv.org/abs/2104.10353). SIGIR 2021. [Entity prediction results, Table 3](https://arxiv.org/pdf/2104.10353#page=7) · [Original RE-GCN implementation](https://github.com/Lee-zix/RE-GCN).
