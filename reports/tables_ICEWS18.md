# ICEWS18: results (mean ± std over seeds, test set)


## Overall, multi-step (paper main setting)

| experiment | seeds | filt MRR | filt H@1 | filt H@3 | filt H@10 | raw MRR | raw H@10 |
|---|---|---|---|---|---|---|---|
| deepworld_ICEWS18_his3_lr0.001_econ-on-fast | 3 | 28.97 ± 0.12 | 19.49 ± 0.12 | 32.46 ± 0.13 | 47.50 ± 0.08 | 27.73 ± 0.11 | 46.95 ± 0.10 |
| deepworld_ICEWS18_his3_lr0.001_econ-on-slow | 3 | 29.04 ± 0.12 | 19.43 ± 0.14 | 32.69 ± 0.12 | 47.77 ± 0.19 | 27.80 ± 0.12 | 47.26 ± 0.20 |
| deepworld_ICEWS18_his3_lr0.001_econ-on-slow+fast | 3 | 29.20 ± 0.02 | 19.65 ± 0.05 | 32.80 ± 0.04 | 47.80 ± 0.06 | 27.93 ± 0.03 | 47.26 ± 0.10 |
| deepworld_ICEWS18_his3_lr0.001_econ-shuffled-slow+fast | 3 | 29.16 ± 0.10 | 19.60 ± 0.12 | 32.76 ± 0.15 | 47.82 ± 0.15 | 27.91 ± 0.08 | 47.31 ± 0.12 |
| regcn_ICEWS18_his3_lr0.001_econ-off | 3 | 29.06 ± 0.19 | 19.52 ± 0.12 | 32.67 ± 0.30 | 47.63 ± 0.22 | 27.81 ± 0.15 | 47.13 ± 0.23 |

## Overall, single-step (ground-truth history)

| experiment | seeds | filt MRR | filt H@1 | filt H@3 | filt H@10 | raw MRR | raw H@10 |
|---|---|---|---|---|---|---|---|
| deepworld_ICEWS18_his3_lr0.001_econ-on-fast | 3 | 32.56 ± 0.13 | 22.38 ± 0.13 | 36.62 ± 0.14 | 52.50 ± 0.16 | 30.99 ± 0.13 | 51.89 ± 0.17 |
| deepworld_ICEWS18_his3_lr0.001_econ-on-slow | 3 | 32.59 ± 0.05 | 22.31 ± 0.04 | 36.70 ± 0.09 | 52.76 ± 0.02 | 31.03 ± 0.05 | 52.12 ± 0.03 |
| deepworld_ICEWS18_his3_lr0.001_econ-on-slow+fast | 3 | 32.59 ± 0.03 | 22.41 ± 0.06 | 36.59 ± 0.04 | 52.66 ± 0.05 | 31.01 ± 0.04 | 52.06 ± 0.06 |
| deepworld_ICEWS18_his3_lr0.001_econ-shuffled-slow+fast | 3 | 32.63 ± 0.05 | 22.41 ± 0.06 | 36.74 ± 0.07 | 52.73 ± 0.05 | 31.06 ± 0.03 | 52.14 ± 0.07 |
| regcn_ICEWS18_his3_lr0.001_econ-off | 3 | 32.56 ± 0.13 | 22.37 ± 0.20 | 36.67 ± 0.13 | 52.48 ± 0.13 | 31.00 ± 0.13 | 51.88 ± 0.10 |

## Shuffle test (same trained econ model, countries' features swapped at test time)

| experiment | mode | filt MRR real | filt MRR shuffled | drop |
|---|---|---|---|---|
| deepworld_ICEWS18_his3_lr0.001_econ-on-fast | multi_step | 28.97 ± 0.12 | 28.77 ± 0.07 | 0.20 ± 0.06 |
| deepworld_ICEWS18_his3_lr0.001_econ-on-fast | single_step | 32.56 ± 0.13 | 32.39 ± 0.05 | 0.17 ± 0.12 |
| deepworld_ICEWS18_his3_lr0.001_econ-on-slow | multi_step | 29.04 ± 0.12 | 28.03 ± 0.20 | 1.01 ± 0.08 |
| deepworld_ICEWS18_his3_lr0.001_econ-on-slow | single_step | 32.59 ± 0.05 | 31.56 ± 0.12 | 1.02 ± 0.10 |
| deepworld_ICEWS18_his3_lr0.001_econ-on-slow+fast | multi_step | 29.20 ± 0.02 | 28.17 ± 0.02 | 1.02 ± 0.02 |
| deepworld_ICEWS18_his3_lr0.001_econ-on-slow+fast | single_step | 32.59 ± 0.03 | 31.55 ± 0.03 | 1.04 ± 0.06 |

## Breakdown by event category and subject country group (multi-step, filtered MRR)

| group | n queries | deepworld_ICEWS18_his3_lr0.001_econ-on-fast | deepworld_ICEWS18_his3_lr0.001_econ-on-slow | deepworld_ICEWS18_his3_lr0.001_econ-on-slow+fast | deepworld_ICEWS18_his3_lr0.001_econ-shuffled-slow+fast | regcn_ICEWS18_his3_lr0.001_econ-off |
|---|---|---|---|---|---|---|
| all | 99090 | 28.97 ± 0.12 | 29.04 ± 0.12 | 29.20 ± 0.02 | 29.16 ± 0.10 | 29.06 ± 0.19 |
| event:aid | 1400 | 32.60 ± 0.15 | 32.49 ± 1.30 | 32.98 ± 0.16 | 32.92 ± 0.45 | 32.58 ± 0.34 |
| event:economic_cooperation | 256 | 25.18 ± 1.22 | 25.41 ± 0.71 | 25.06 ± 0.96 | 25.06 ± 0.49 | 24.71 ± 1.65 |
| event:protests | 2628 | 52.83 ± 0.12 | 52.77 ± 0.63 | 53.13 ± 0.36 | 53.16 ± 0.29 | 53.00 ± 0.19 |
| event:sanctions | 744 | 38.08 ± 0.76 | 38.13 ± 1.45 | 38.36 ± 1.00 | 37.52 ± 0.52 | 38.56 ± 0.21 |
| subject:High income | 36099 | 24.16 ± 0.32 | 24.24 ± 0.05 | 24.54 ± 0.29 | 24.51 ± 0.26 | 24.22 ± 0.33 |
| subject:Low income | 5565 | 34.51 ± 0.65 | 34.18 ± 0.24 | 34.56 ± 0.10 | 34.67 ± 0.21 | 34.60 ± 0.40 |
| subject:Lower middle income | 30277 | 36.76 ± 0.11 | 36.79 ± 0.12 | 36.83 ± 0.11 | 36.75 ± 0.15 | 36.89 ± 0.02 |
| subject:Not classified | 774 | 25.55 ± 0.70 | 25.89 ± 0.66 | 25.19 ± 0.46 | 25.57 ± 0.16 | 25.09 ± 0.50 |
| subject:Upper middle income | 21303 | 27.46 ± 0.27 | 27.65 ± 0.26 | 27.64 ± 0.34 | 27.62 ± 0.21 | 27.51 ± 0.34 |
| subject:no country | 5072 | 17.51 ± 0.54 | 17.66 ± 0.81 | 18.05 ± 0.12 | 17.90 ± 0.46 | 17.77 ± 0.40 |
