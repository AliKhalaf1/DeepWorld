# Does economics add predictive value beyond country identity?

**The experiment did not establish a consistent benefit.** Adding indicators to country ID increased mean filtered MRR with graph memory by 0.057 points on ICEWS05-15. Only seed 44 improved. The sample standard deviation of the three paired changes was 0.378 points. All seeds lost accuracy on previously unseen facts.

## Paired test results

Each row compares two separately trained models with the same seed, 32 memory slots and both local and global corrections. The metric is time-filtered multi-step entity MRR multiplied by 100. Differences use unrounded scores.

| Seed | Country ID + memory | Country ID + economics + memory | Change |
|---|---:|---:|---:|
| 42 | 41.549 | 41.311 | −0.239 |
| 43 | 40.721 | 40.647 | −0.074 |
| 44 | 40.739 | 41.222 | +0.483 |
| **Mean** | **41.003** | **41.060** | **+0.057** |

| Test condition | Queries | Country ID | Country ID + economics | Mean change |
|---|---:|---:|---:|---:|
| Backbone alone | 92,318 | 39.392 | 39.086 | −0.306 |
| Memory, repeated facts | 55,554 | 57.479 | 57.735 | +0.256 |
| Memory, unseen facts | 36,764 | 16.106 | 15.863 | −0.244 |

The [paired CSV](country_econ.csv) includes Hits@1, Hits@3 and Hits@10 for each seed. The [original study](study.md) describes the graph architecture and earlier comparisons.

## What changed

The joint model adds a bias-free projection of 15 economic values and their 15 missingness flags to the learned 64-dimensional country vector before ReLU. This adds 1,920 parameters. The projection starts at zero so the initial output matches the country-only model without changing the random sequence for the other weights. Both terms learn during training. The common output projection, gate and unknown-country handling stay the same. The graph memory receives no direct economic similarity inputs. Frequency fusion is disabled throughout.

Each backbone completed ten epochs of 3,242 updates. Single-step raw validation MRR selected the backbone checkpoint. The frozen backbone then supplied twelve origins per memory epoch, with 384 batches of 256 queries. Filtered multi-step validation MRR selected the memory weights with patience three. The test history includes training and validation through day 3646. No test event updated the history.

## Limits

The existing country-only runs used RTX 4090s. The joint runs used an RTX 2080 Super Max-Q for seeds 42 and 43 and an RTX 4090 for seed 44. Seed and hardware differences cannot be separated here. The comparison spans three seeds on one historical split used in prior experiments. It tests this particular fusion mechanism and cannot establish how other economic representations would perform.

## Reproduction

With the [training prerequisites](../README.md) installed, run the following in a fresh checkout with the original controls. The comparison script reads the original run names. In a directory with existing results the trainer creates suffixed folders to protect earlier runs.

```powershell
foreach ($seed in 42,43,44) {
    python scripts/run_controls.py country_econ $seed --seconds 21600
}
python -X utf8 scripts/compare_country_econ.py
```
