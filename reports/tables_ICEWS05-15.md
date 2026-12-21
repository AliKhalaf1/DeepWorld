# ICEWS05-15: results (mean ± std over seeds, test set)


## Overall, multi-step (paper main setting)

| experiment | seeds | filt MRR | filt H@1 | filt H@3 | filt H@10 | raw MRR | raw H@10 |
|---|---|---|---|---|---|---|---|
| deepworld_ICEWS05-15_his10_lr0.001_econ-on-fast | 3 | 38.54 ± 0.04 | 28.00 ± 0.04 | 43.36 ± 0.06 | 59.19 ± 0.06 | 37.67 ± 0.05 | 59.04 ± 0.07 |
| deepworld_ICEWS05-15_his10_lr0.001_econ-on-slow | 3 | 38.88 ± 0.35 | 28.52 ± 0.35 | 43.30 ± 0.48 | 59.11 ± 0.26 | 38.01 ± 0.34 | 58.94 ± 0.25 |
| deepworld_ICEWS05-15_his10_lr0.001_econ-on-slow+fast | 3 | 38.91 ± 0.28 | 28.46 ± 0.38 | 43.36 ± 0.37 | 59.48 ± 0.39 | 38.04 ± 0.24 | 59.34 ± 0.40 |
| deepworld_ICEWS05-15_his10_lr0.001_econ-shuffled-slow+fast | 3 | 38.72 ± 0.13 | 28.23 ± 0.42 | 43.41 ± 0.47 | 59.28 ± 0.25 | 37.85 ± 0.12 | 59.10 ± 0.23 |
| regcn_ICEWS05-15_his10_lr0.001_econ-off | 3 | 38.62 ± 0.10 | 28.17 ± 0.09 | 43.25 ± 0.29 | 59.02 ± 0.30 | 37.71 ± 0.06 | 58.88 ± 0.30 |

## Overall, single-step (ground-truth history)

| experiment | seeds | filt MRR | filt H@1 | filt H@3 | filt H@10 | raw MRR | raw H@10 |
|---|---|---|---|---|---|---|---|
| deepworld_ICEWS05-15_his10_lr0.001_econ-on-fast | 3 | 48.09 ± 0.13 | 37.36 ± 0.21 | 53.94 ± 0.07 | 68.57 ± 0.04 | 46.81 ± 0.11 | 68.40 ± 0.04 |
| deepworld_ICEWS05-15_his10_lr0.001_econ-on-slow | 3 | 48.17 ± 0.06 | 37.46 ± 0.07 | 53.89 ± 0.05 | 68.82 ± 0.04 | 46.93 ± 0.07 | 68.63 ± 0.08 |
| deepworld_ICEWS05-15_his10_lr0.001_econ-on-slow+fast | 3 | 48.16 ± 0.15 | 37.35 ± 0.19 | 54.03 ± 0.13 | 68.88 ± 0.07 | 46.92 ± 0.13 | 68.69 ± 0.07 |
| deepworld_ICEWS05-15_his10_lr0.001_econ-shuffled-slow+fast | 3 | 48.11 ± 0.06 | 37.36 ± 0.01 | 53.91 ± 0.18 | 68.58 ± 0.04 | 46.85 ± 0.05 | 68.40 ± 0.05 |
| regcn_ICEWS05-15_his10_lr0.001_econ-off | 3 | 47.91 ± 0.19 | 37.18 ± 0.12 | 53.79 ± 0.38 | 68.37 ± 0.25 | 46.66 ± 0.16 | 68.20 ± 0.24 |

## Shuffle test (same trained econ model, countries' features swapped at test time)

| experiment | mode | filt MRR real | filt MRR shuffled | drop |
|---|---|---|---|---|
| deepworld_ICEWS05-15_his10_lr0.001_econ-on-fast | multi_step | 38.54 ± 0.04 | 38.52 ± 0.20 | 0.02 ± 0.19 |
| deepworld_ICEWS05-15_his10_lr0.001_econ-on-fast | single_step | 48.09 ± 0.13 | 47.85 ± 0.14 | 0.24 ± 0.11 |
| deepworld_ICEWS05-15_his10_lr0.001_econ-on-slow | multi_step | 38.88 ± 0.35 | 35.56 ± 0.07 | 3.32 ± 0.34 |
| deepworld_ICEWS05-15_his10_lr0.001_econ-on-slow | single_step | 48.17 ± 0.06 | 44.90 ± 0.19 | 3.27 ± 0.15 |
| deepworld_ICEWS05-15_his10_lr0.001_econ-on-slow+fast | multi_step | 38.91 ± 0.28 | 36.13 ± 0.31 | 2.78 ± 0.22 |
| deepworld_ICEWS05-15_his10_lr0.001_econ-on-slow+fast | single_step | 48.16 ± 0.15 | 45.27 ± 0.20 | 2.89 ± 0.19 |

## Breakdown by event category and subject country group (multi-step, filtered MRR)

| group | n queries | deepworld_ICEWS05-15_his10_lr0.001_econ-on-slow+fast | regcn_ICEWS05-15_his10_lr0.001_econ-off |
|---|---|---|---|
| all | 92318 | 38.91 ± 0.28 | 38.62 ± 0.10 |
| event:aid | 1198 | 40.49 ± 0.69 | 41.09 ± 0.20 |
| event:economic_cooperation | 346 | 32.70 ± 0.50 | 32.61 ± 1.11 |
| event:protests | 590 | 60.74 ± 0.36 | 60.06 ± 0.97 |
| event:sanctions | 518 | 53.31 ± 1.90 | 53.05 ± 1.85 |
| subject:High income | 31559 | 38.72 ± 0.32 | 38.37 ± 0.38 |
| subject:Low income | 7411 | 40.81 ± 0.40 | 41.53 ± 0.43 |
| subject:Lower middle income | 21836 | 43.67 ± 0.25 | 43.17 ± 0.33 |
| subject:Not classified | 868 | 33.85 ± 2.77 | 33.68 ± 1.06 |
| subject:Upper middle income | 26792 | 37.30 ± 0.67 | 36.92 ± 0.33 |
| subject:no country | 3852 | 22.21 ± 0.62 | 22.31 ± 0.53 |
