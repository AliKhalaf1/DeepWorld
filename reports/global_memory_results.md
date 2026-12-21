# ICEWS05-15 global historical memory

**Follow-up.** The [completed controls](study.md) include the missing shuffled graph-memory run, a static country-ID comparison and a validation-tuned hybrid. The country-ID control changes how we interpret the economic gain. This page preserves the first comparison and pilot.

## Three-seed comparison

**Global memory helped on every seed, even without economic data.** Over seeds 42, 43 and 44, graph memory raised filtered multi-step entity MRR from **38.80 to 40.22**. Economic features in the backbone raised that score to **40.76**. Feeding economic similarity directly to memory gave **40.68**.

**Simple frequency fusion remains competitive.** On the same economic backbones, it scored **40.80**. Graph memory was 0.05 points lower overall, 1.79 higher on previously unseen facts and 1.26 lower on repeated facts. Both methods lost accuracy on unseen facts compared with leaving the economic backbone alone. The one-epoch pilot below overstated the advantage of learned memory over frequency fusion.

**Correct country assignment helped modestly.** With economic inputs in both places, the real mapping beat the shuffled control by 0.211–0.285 points across all three seeds, averaging **+0.24**. Without memory the advantage averaged +0.14 and reversed on seed 43. The strongest evidence for economics comes from comparing the full model with the shuffled model. The strongest evidence for memory comes from comparing each frozen backbone with itself.

### Full test results

Each row averages three independent training seeds on the same 92,318 directed test queries. Scores are percentages. The ± values are sample standard deviations across seeds. History includes training and validation through day 3646 and stays fixed. Repeated and unseen columns give filtered MRR on 55,554 and 36,764 queries, respectively. Differences use unrounded scores.

| ID | Backbone | Added method | Filtered MRR | Hits@1 | Hits@3 | Hits@10 | Repeated | Unseen |
|---|---|---|---:|---:|---:|---:|---:|---:|
| A | RE-GCN | None | 38.80 ± 0.42 | 28.41 | 43.40 | 59.23 | 54.53 | 15.03 |
| B | Economic | None | 38.98 ± 0.43 | 28.74 | 43.37 | 59.24 | 54.36 | 15.75 |
| C | Shuffled | None | 38.84 ± 0.21 | 28.42 | 43.51 | 59.24 | 54.33 | 15.44 |
| D | RE-GCN | Graph memory | 40.22 ± 0.11 | 29.72 | 45.10 | 60.75 | 57.17 | 14.61 |
| E | Economic | Graph memory | 40.76 ± 0.36 | 30.26 | 45.52 | 61.41 | 57.50 | 15.47 |
| F | Economic | Economic memory | 40.68 ± 0.49 | 30.21 | 45.38 | 61.22 | 57.36 | 15.49 |
| G | Shuffled | Shuffled memory | 40.44 ± 0.46 | 29.96 | 45.21 | 60.95 | 57.12 | 15.24 |
| H | RE-GCN | Frequency fusion | 40.59 ± 0.26 | 29.96 | 45.53 | 61.56 | 58.84 | 13.02 |
| I | Economic | Frequency fusion | 40.80 ± 0.29 | 30.29 | 45.54 | 61.60 | 58.76 | 13.68 |
| J | Shuffled | Frequency fusion | 40.69 ± 0.09 | 30.09 | 45.45 | 61.59 | 58.73 | 13.43 |

Graph memory uses the learned residual with both economic compatibility channels zeroed. Economic memory uses the same architecture with those two channels enabled. Shuffled runs apply one fixed country derangement to the backbone and, when enabled, the memory lookup. Frequency fusion uses the existing recurrence weight of 0.3 and requires no new training.

### Where the gain came from

| Paired contrast in filtered MRR | Seed 42 | Seed 43 | Seed 44 | Mean ± SD | Relative gain |
|---|---:|---:|---:|---:|---:|
| D − A · Memory without economics | +0.954 | +1.561 | +1.753 | +1.423 ± 0.417 | +3.67% |
| E − B · Graph memory on economic backbone | +1.666 | +1.827 | +1.842 | +1.778 ± 0.097 | +4.56% |
| F − B · Economic memory on economic backbone | +1.624 | +1.563 | +1.920 | +1.702 ± 0.191 | +4.37% |
| B − A · Economics without memory | +0.143 | +0.015 | +0.392 | +0.184 ± 0.192 | +0.47% |
| B − C · Correct vs shuffled without memory | +0.359 | -0.085 | +0.136 | +0.137 ± 0.222 | +0.35% |
| E − D · Economic backbone with graph memory | +0.856 | +0.281 | +0.480 | +0.539 ± 0.292 | +1.34% |
| F − E · Economic similarity in memory | -0.043 | -0.264 | +0.079 | -0.076 ± 0.174 | -0.19% |
| F − D · Both economic inputs | +0.813 | +0.018 | +0.559 | +0.463 ± 0.406 | +1.15% |
| F − G · Correct vs shuffled with memory | +0.285 | +0.211 | +0.232 | +0.243 ± 0.038 | +0.60% |
| E − I · Graph memory vs frequency fusion | +0.002 | -0.127 | -0.010 | -0.045 ± 0.071 | -0.11% |
| F − A · Full model vs RE-GCN | +1.767 | +1.578 | +2.313 | +1.886 ± 0.381 | +4.86% |

These comparisons describe sensitivity to training seeds on one split. All seeds share test events and one shuffle. E versus D changes both the input information and the backbone architecture. F versus G controls the architecture but changes both uses of country information. The follow-up added the shuffled counterpart of E with the compatibility channels off. It scored 40.30 against 40.76 for E and 41.00 for the country-ID control.

### Comparison with the RE-GCN paper

[Li et al., Table 3](https://arxiv.org/pdf/2104.10353#page=7) reports **raw** entity rankings without ground-truth updates. We evaluated both plausible cutoffs because the [paper's description](https://arxiv.org/pdf/2104.10353#page=6) and [released test code](https://github.com/Lee-zix/RE-GCN/blob/master/src/main.py#L175-L183) differ. The first four numeric columns use training plus validation history for our runs. The last two repeat raw MRR and the gap to the same paper number with history frozen at day 3242, the end of training.

| Method | Raw MRR | Hits@1 | Hits@3 | Hits@10 | Δ vs paper | Train-only MRR | Δ vs paper |
|---|---:|---:|---:|---:|---:|---:|---:|
| RE-GCN, Table 3 | 38.27 | 27.43 | 43.06 | 59.93 | — | — | — |
| A. RE-GCN | 37.90 ± 0.41 | 27.02 | 42.95 | 59.04 | -0.37 | 36.82 ± 0.37 | -1.45 |
| B. Economic | 38.10 ± 0.40 | 27.33 | 42.90 | 59.08 | -0.17 | 37.44 ± 0.39 | -0.83 |
| C. Shuffled | 37.95 ± 0.20 | 27.02 | 43.08 | 59.08 | -0.32 | 37.44 ± 0.27 | -0.83 |
| D. RE-GCN + graph memory | 39.28 ± 0.10 | 28.25 | 44.65 | 60.57 | +1.01 | 38.02 ± 0.12 | -0.25 |
| E. Economic + graph memory | 39.81 ± 0.36 | 28.74 | 45.11 | 61.20 | +1.54 | 38.87 ± 0.31 | +0.60 |
| F. Economic + economic memory | 39.74 ± 0.48 | 28.69 | 44.98 | 61.02 | +1.47 | 38.83 ± 0.34 | +0.56 |
| G. Shuffled + shuffled memory | 39.49 ± 0.42 | 28.46 | 44.78 | 60.77 | +1.22 | 38.70 ± 0.28 | +0.43 |
| H. RE-GCN + frequency fusion | 39.67 ± 0.25 | 28.52 | 44.98 | 61.42 | +1.40 | 37.64 ± 0.31 | -0.63 |
| I. Economic + frequency fusion | 39.90 ± 0.27 | 28.88 | 45.02 | 61.44 | +1.63 | 38.31 ± 0.36 | +0.04 |
| J. Shuffled + frequency fusion | 39.76 ± 0.08 | 28.64 | 44.91 | 61.45 | +1.49 | 38.29 ± 0.15 | +0.02 |

The economic backbone with graph memory (E) exceeded the paper’s raw MRR on all three seeds under both cutoffs. Its average margin was **1.54 points** with validation history and **0.60 points** with training history alone. Under the latter cutoff Hits@10 was **59.53**, below the paper's **59.93**. The paper gives one reference value, so a difference from that number is descriptive. The matched comparisons above measure the effect on our implementation.

### Protocol and verification

- Each of nine fresh backbones trained for ten epochs of 3,242 updates with the same settings and a ten-day history. We selected the best epoch by raw single-step validation MRR. The archived models and the pilot below used different training budgets.
- We froze those backbones for 12 memory fits. Each used 12 training cutoffs, 98,304 examples and 384 batches per epoch. Memory selection used filtered fixed-history MRR on all 92,604 validation queries, at most ten epochs and patience three. The same economic backbone and random seed were reused for E and F. No test events entered the history or the selection rule.
- Across the 12 comparisons, cached and original filtered baseline scores differed by at most 0.000006 MRR points. Reloading the selected weights reproduced the raw baseline and memory scores within 0.01 points. A second local evaluation hid all future economic rows and reproduced filtered MRR within 0.001 points. All scores were finite. Changing target labels left the logits unchanged, and memory left every candidate score unchanged for all 969 queries without subject history.
- Backbones took 891–2,739 seconds each on RTX 4090s, including input loading, validation and checkpointing. Two economics-off jobs shared a card because the account allowed eight GPUs. All nine selected the tenth epoch. Memory took 13–42 seconds per fit including primary evaluation, with 3–22 seconds of optimization and 0.3–1.3 seconds per filtered memory test. Peak allocation was 2,233 MiB for the backbone and 713 MiB for memory. The residual adds 105,026 weights, or 1.32% of the economic model and 1.33% of plain RE-GCN.
- [Per-seed metrics in CSV](icews0515_ablation.csv) include raw rankings for both cutoffs and filtered rankings for the primary cutoff. The [run directories](../runs/) contain each backbone's `backbone.json` and `fixed_history.json`, plus a separate `results.json` for each memory fit. Model checkpoints and `memory.pt` remain local. The downloaded metadata records the original Runpod path. Use the local directory of the same name under `runs/`.

**Recommendation.** Keep the economic backbone and graph memory as the learned model, and keep frequency fusion as a required baseline. Prioritize reducing the loss on unseen facts before committing to joint training. The seed-42 result of 41.09 is promising under the original rubric, below the 42.23 target. Its matched gain is 1.67 points over the new 39.43 baseline. The archived 39.23 is a separate reference.

To reproduce one job from the project root, run `python scripts/run_ablation.py on 42` with CUDA. Use modes `off`, `on` and `shuffled` and seeds 42–44 for the full grid. The default wall-clock allowance is 6,000 seconds per job. Increase `--seconds` on slower GPUs and verify ten complete epochs. Run `python scripts/evaluate_ablation.py runs/<backbone-directory>` on the selected weights to reproduce frequency fusion and the additional history cutoff.

---

### Runpod execution record

The nine jobs used eight Secure Cloud RTX 4090s in EU-RO-1 at $0.89 per GPU-hour. The official template `runpod-torch-v280` supplied `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`. From first creation to final termination took about 50 minutes, including transfers. The initial batch cost approximately $3.38. The follow-up batch cost approximately $6.31. Both batches ended with all rented pods and storage removed.

| Training job and checkpoint metadata | Approximate minutes rented |
|---|---:|
| [on-42](../runs/ablation_ICEWS05-15_his10_lr0.001_econ-on-slow+fast_seed42/backbone.json) | 26.4 |
| [on-43](../runs/ablation_ICEWS05-15_his10_lr0.001_econ-on-slow+fast_seed43/backbone.json) | 24.0 |
| [on-44](../runs/ablation_ICEWS05-15_his10_lr0.001_econ-on-slow+fast_seed44/backbone.json) | 25.5 |
| [shuffled-42](../runs/ablation_ICEWS05-15_his10_lr0.001_econ-shuffled-slow+fast_seed42/backbone.json) | 49.1 |
| [shuffled-43](../runs/ablation_ICEWS05-15_his10_lr0.001_econ-shuffled-slow+fast_seed43/backbone.json) | 24.4 |
| [shuffled-44](../runs/ablation_ICEWS05-15_his10_lr0.001_econ-shuffled-slow+fast_seed44/backbone.json) | 24.9 |
| [off-42](../runs/ablation_ICEWS05-15_his10_lr0.001_econ-off_seed42/backbone.json) | 17.5 |
| [off-43](../runs/ablation_ICEWS05-15_his10_lr0.001_econ-off_seed43/backbone.json) and [off-44](../runs/ablation_ICEWS05-15_his10_lr0.001_econ-off_seed44/backbone.json) | 34.6 |

## Initial one-epoch pilot

**Learned memory reached 41.16 filtered multi-step entity MRR on the full test
split.** It gained **5.35 points** over the same frozen DeepWorld weights and
**1.68 points** over frequency fusion. Most of the gain came from repeated facts.

The original seed-42 weights were missing. I trained a new economic backbone from
scratch using the archived configuration. It completed one full epoch within
the training allocation. The ten-epoch comparison above supersedes this pilot.

## Pilot comparison with the RE-GCN paper

**DeepWorld with learned memory exceeded RE-GCN's published raw MRR under both
history cutoffs.** With training and validation history it scored **40.16**,
up **1.89 points**. With only training history it scored **38.51**, up **0.24
points**, though Hits@10 fell by 0.81 points.

[Li et al., Table 3](https://arxiv.org/pdf/2104.10353#page=7) reports **raw**
multi-step entity ranks on ICEWS05-15. The comparison uses the RE-GCN row
without ground-truth updates. [Section 5.1.4](https://arxiv.org/pdf/2104.10353#page=6)
describes freezing the state at the end of training. The authors'
[released test code](https://github.com/Lee-zix/RE-GCN/blob/master/src/main.py#L175-L183)
passes training and validation snapshots together, as DeepWorld does by default.
The table shows both interpretations because the origin used to generate the
published numbers is unclear.

| Model | Fixed history | Raw MRR | Hits@1 | Hits@3 | Hits@10 | Δ MRR vs paper |
|---|---|---:|---:|---:|---:|---:|
| RE-GCN, Table 3 | Published reference | 38.27 | 27.43 | 43.06 | 59.93 | — |
| DeepWorld | Train only | 35.01 | 24.81 | 39.29 | 54.97 | −3.26 |
| + Frequency fusion | Train only | 37.27 | 26.96 | 41.69 | 57.47 | −1.00 |
| + Learned memory | Train only | 38.51 | 27.89 | 43.60 | 59.12 | +0.24 |
| DeepWorld | Train + validation | 35.00 | 24.57 | 39.01 | 55.51 | −3.27 |
| + Frequency fusion | Train + validation | 38.57 | 27.73 | 43.25 | 59.86 | +0.30 |
| **+ Learned memory** | **Train + validation** | **40.16** | **28.93** | **45.80** | **61.98** | **+1.89** |

The [raw evaluation](../runs/global_memory_fresh_deepworld_ICEWS05-15_his10_lr0.001_econ-on-slow+fast_seed42/raw_comparison.json)
reuses the same seed-42 backbone and validation-selected memory epoch 2 across
all 92,318 test queries. The two origins are days 3242 and 3646. Both runs keep
all candidates, including other correct answers on the same day. No weights
were changed. These follow-up evaluations are outside the original timing budget.
This is a single-seed comparison with a published score. The filtered 41.16
below uses a different ranking rule.

## Time-aware filtered results

The [archived seed-42 results](../runs/deepworld_ICEWS05-15_his10_lr0.001_econ-on-slow+fast_seed42/results.json)
record epoch 16 for the ten-day slow + fast economic model. The following values
are time-aware filtered entity metrics multiplied by 100.

| Fixed-history test method | MRR | Hits@1 | Hits@3 | Hits@10 | Δ MRR vs A | Relative |
|---|---:|---:|---:|---:|---:|---:|
| A. Fresh DeepWorld, frozen | 35.81 | 25.85 | 39.39 | 55.64 | — | — |
| B. Existing frequency fusion | 39.47 | 29.17 | 43.76 | 60.04 | +3.67 | +10.24% |
| C. Learned memory | **41.16** | **30.53** | **46.30** | **62.13** | **+5.35** | **+14.93%** |
| DeepWorld, archived reference only | 39.23 | 28.81 | 43.68 | 59.90 | — | — |

Differences use unrounded scores. The fresh baseline was 3.42 points below the
archived run. The final score was 1.92 points above that reference, placing it
in the requested **promising** range, below the 42.23 target. This cross-run
difference cannot establish the memory effect on the archived model.

| Test facts | Method | MRR | Hits@1 | Hits@3 | Hits@10 |
|---|---|---:|---:|---:|---:|
| Repeated (55,554 queries) | A | 49.99 | 37.88 | 55.70 | 73.48 |
| | B | 57.40 | 44.50 | 64.49 | 82.68 |
| | C | 58.64 | 45.70 | 66.60 | 83.46 |
| Unseen (36,764 queries) | A | 14.39 | 7.67 | 14.75 | 28.69 |
| | B | 12.39 | 6.01 | 12.44 | 25.83 |
| | C | 14.73 | 7.61 | 15.62 | 29.88 |

Memory raised repeated-fact MRR by 8.66 points and unseen-fact MRR by 0.34.
Unseen Hits@1 slipped by 0.06 points. Frequency fusion lost 2.00 MRR points
on unseen facts. With only one seed, the small unseen changes remain uncertain.

**Initial recommendation before the three-seed study.** A longer controlled run is warranted. First train the
economic backbone to its usual validation stopping point and repeat the frozen
comparison across seeds. If the advantage over frequency fusion persists,
test joint end-to-end training. The short run may give memory more room to
compensate for an undertrained decoder.

## Selection, runtime and artifacts

The [backbone log](../runs/fresh_deepworld_ICEWS05-15_his10_lr0.001_econ-on-slow+fast_seed42/backbone.json)
records 3,242 updates, epoch 0 in zero-based indexing, and 44.90 raw single-step
validation MRR. Another complete backbone epoch was projected to exceed its
allocation. With history fixed at the end of training, the full filtered
validation baseline was **37.37**. The memory validation sequence was 41.75,
**42.08**, 41.87, 41.54 and 41.82. Epoch 2 won by 4.71 points over the baseline.
Patience three stopped fitting after epoch 5. No test metrics informed selection.

The [complete run results](../runs/global_memory_fresh_deepworld_ICEWS05-15_his10_lr0.001_econ-on-slow+fast_seed42/results.json)
include per-epoch loss, metrics, configuration and timings. The new backbone
directory holds `checkpoint.pt` and `last.pt`. The memory directory holds
`memory.pt` separately. Git ignores these local weights.

| Stage | Seconds |
|---|---:|
| Fresh backbone, including input setup, validation and saving | 733.06 |
| Backbone optimizer pass alone | 682.90 |
| Memory experiment including loading, caching, training and all evaluations | 109.56 |
| Training cache construction | 7.75 |
| Memory optimizer passes, five epochs | 33.92 |
| Validation ranking, baseline plus five memory passes | 14.67 |
| Original day-by-day test evaluator, all metrics | 23.91 |
| Cached filtered test ranking A / B / C | 1.23 / 5.46 / 2.76 |
| Frequency index construction | 2.97 |
| **Total wall time including process startup** | **850.7** |

Stage subtotals overlap. Peak PyTorch allocation was **2,229.24 MiB** for
backbone training and **701.99 MiB** for the separate memory process. The first
five memory updates took 0.412 seconds. All 12 origins fit on GPU at batch size
256. Each memory epoch used 384 batches.

## Checks performed

- The original evaluator measured 35.809341 MRR on the fresh checkpoint.
  Disabling memory in the cached path gave 35.809347, an absolute difference of
  0.000006 points, within the requested 0.01 tolerance.
- In a separate post-run audit I reloaded both checkpoints, replaced all economic
  rows after day 3646 with NaNs in memory, and ran the original entity decoder
  on each test day with the fixed state. All 92,318 queries had finite scores.
  The full A and C metrics matched the saved results. For all 969 test queries
  without subject history, the learned residual left every logit exactly unchanged.
  This additional verification is outside the experiment timings above.
- The hardware was an NVIDIA GeForce RTX 2080 Super with Max-Q Design. The runner
  reported 7,115 MiB free out of 8,192 MiB. The local environment uses PyTorch
  2.14.1+cu126. The system Python has CPU-only PyTorch.
- ICEWS05-15 contains 10,488 entities and 251 forward relations. The chronological
  train, validation and test files contain 368,868, 46,302 and 46,159 facts
  respectively. All 15 saved indicator audits report a minimum availability gap
  of zero days under the repository's release rules.
- On real data, CPU index construction and retrieval took 6.19 seconds summed over
  12 training prefixes and 1.20 seconds for the validation prefix. These timings
  exclude embedding computation and ranking. The 92,604 validation queries included
  23,532 distinct subject-relation keys and 4,410 queries with no subject history.
  All queries are retained.
- With the saved model dimensions, the backbone has 7,975,092 parameters. Memory
  adds **105,026** trainable parameters, a **1.317%** increase. These counts require
  only the architecture.
- Six synthetic tests passed on both CPU and CUDA. They cover future-event
  exclusion, inverse edges, truncation, training cutoffs, equivalence to the
  original scorer, frequency fusion and filter on a toy graph, freezing, zero initialization,
  no-history identity after updates and separate checkpoint reload.

## Implementation and protocol

The design takes inspiration from the repeating and global history components of
[RLGNet](https://arxiv.org/abs/2404.00586). This is a lightweight residual
experiment. The existing RE-GCN, economic fusion, static graph and both decoders
are unchanged. The implementation touched the following files.

| File | Purpose |
|---|---|
| `deepworld/models/global_memory.py` | Sparse history, economic compatibility and attention |
| `configs/icews0515_global_memory.yaml` | Experiment settings |
| `scripts/train_memory.py` | Checkpoint checks, frozen caches, fitting and full ranking |
| `scripts/train_memory_from_scratch.py` | Share the experiment budget between a fresh backbone and memory |
| `deepworld/train.py` | Optional backbone time limit, GPU logging and deferred test evaluation |
| `tests/test_global_memory.py` | Synthetic regression tests |
| `reports/global_memory_results.md` | Protocol, evidence and limitations |

For a cutoff $c$, the last known day is $u=c-1$. Each directed fact and pair has
a count $n$ and a last date $l$ in the prefix $t<c$. Both directions are indexed,
with inverse relation IDs offset by 251. For each $(s,r)$ we rank prior exact
objects first, filling free slots with distinct neighbors under other relations.
Within either group the retrieval score is

$$
\log(1+n)-0.55\log(1+u-l).
$$

Each of at most 32 slots represents the latest matching event and its aggregate
statistics. Lookup receives only the subject and relation. The features include
exact and pair frequencies and ages, relation match, candidate activity and the
candidate's frozen score relative to the maximum. Economic compatibility uses
cosine similarity over jointly observed indicators at $u$ and a coverage flag.

For horizon $h$, query and event projections use frozen, scaled embeddings
$e$ and $r$, event features $f_i$, and learned affine maps. Each of two heads uses
32 dimensions.

$$
q=W_q[e_s;r;\log(1+h)],\quad (k_i,v_i)=W_{kv}[e_i;r_i;f_i],
\quad a_i=\operatorname{softmax}_{i\in H}(q^\top k_i/\sqrt{32}),
\quad z=\operatorname{concat}_{heads}\sum_i a_i v_i.
$$

With frozen ConvTransE logits $b_j$, normalized entity vectors $E_j$ and event
object IDs $o_i$, the corrected logits are

$$
g=\mathbf{1}_{|H|>0}\,\sigma(W_g[q;z]),\qquad
L_j=b_j+g\left(E_j^\top W_z z+\sum_{i:o_i=j}
\operatorname{MLP}([q;z;v_i;a_i;f_i])\right).
$$

Both output projections start at zero. Empty histories have zero gate and
context. The dense context projection can change the scores of unseen candidates.
Cross-entropy consumes raw logits over all 10,488 entities in query batches,
including all incorrect high-scoring candidates. No negative sampling is needed.
The existing probability-based recurrence mixture runs only as comparison B
with its default entity weight of 0.3 when time allows.

The fresh run uses the original training loss, snapshot shuffling, Adam optimizer
and raw single-step validation MRR selection. The only configuration change is
the experiment name. A separate time limit reserves six minutes for the memory
experiment and avoids starting another backbone epoch when it is unlikely to fit.
The standard training path retains its existing test behavior.

The memory runner loads the saved configuration, checks the epoch and economic buffers,
freezes the entire model in evaluation mode and caches one ten-day state per
origin. It stores decoder vectors and sparse retrievals per unique key. It uses
FP32 frozen scoring, CUDA mixed precision for memory training, CPU cache offload
when VRAM is limited and full FP32 evaluation. The 1,800-second budget includes
startup, preprocessing, fitting and evaluation. Timing and available VRAM govern
batch size, training volume and the evaluation reserve.

Training samples 4,096 events in each of 12 overlapping 370-day windows wholly
within training, yielding 98,304 directed examples before budget reductions.
The last known days range from 956 to 2872. Only the memory is optimized with
AdamW, seed 42, learning rate 0.001, weight decay 0.00001, batch size up to 256,
dropout 0.1, gradient clipping at 1.0, ten epochs maximum and patience three.
Validation fixes history through day 3242. The highest full filtered validation
MRR selects the epoch. Only then does testing fix history through day 3646,
using train plus validation. The disabled-memory result must agree with the
original day-by-day evaluator on the same weights within 0.01 MRR points
before comparing methods.

Every test method ranks all entities for all 92,318 forward and inverse queries.
The repository's same-day filters remove other correct answers. Repeated means
the exact directed triple appeared anywhere in the available prefix, even if
outside the retrieved slots. All remaining triples are unseen. The loader reads
the splits together, but test events never enter training, selection or history.

The historical windows share a backbone and economic standardization fitted on
the original full training split. They simulate historical origins for training
the residual and cannot serve as independent rolling backtests. The economic
table also retains the project's current-vintage WDI and monthly IMF revision
limitation. No future table row is queried for prediction.

## Reproduction

From the repository root on this machine, run the full budgeted experiment with

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/train_memory_from_scratch.py
```

The number of backbone epochs depends on throughput. To reuse a specific run,
invoke `scripts/train_memory.py --backbone <run-directory>` with the same Python.
The runner accepts the new `backbone.json` metadata or a completed original
run with `results.json`. Each invocation with a valid checkpoint creates a new
`runs/global_memory_*` directory with `log.txt`, `results.json` and, after model
selection, `memory.pt`. Metrics in JSON are fractions. Changes are stored as
absolute MRR points and relative percentages.
