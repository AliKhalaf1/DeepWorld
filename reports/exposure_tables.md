# ICEWS05-15 economic decoder results

Filtered multi-step MRR on a 100-point scale. Means and sample standard deviations use three training seeds.

| Model | 42 | 43 | 44 | Mean ± SD | Repeated | Unseen | Domestic | International |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen RE-GCN | 39.283 | 38.542 | 38.566 | 38.797 ± 0.421 | 54.529 | 15.026 | 53.904 | 27.198 |
| Current indicators + actor gate | 39.216 | 39.029 | 38.585 | 38.943 ± 0.324 | 54.822 | 14.949 | 53.616 | 27.807 |
| 12-month GRU | 39.161 | 38.466 | 38.609 | 38.745 ± 0.367 | 54.468 | 14.987 | 53.908 | 27.082 |
| 12-month GRU + actor gate | 39.203 | 39.120 | 39.164 | 39.162 ± 0.042 | 55.158 | 14.991 | 53.437 | 28.402 |
| Trade dependence | 39.270 | 38.578 | 38.804 | 38.884 ± 0.353 | 54.590 | 15.149 | 53.738 | 27.598 |
| Aid dependence | 39.273 | 38.538 | 38.577 | 38.796 ± 0.414 | 54.528 | 15.023 | 53.903 | 27.193 |
| Relative GDP and shared price exposure | 39.364 | 38.677 | 38.810 | 38.950 ± 0.364 | 54.732 | 15.103 | 53.824 | 27.621 |
| All bilateral features | 39.345 | 38.759 | 38.841 | 38.982 ± 0.318 | 54.758 | 15.143 | 53.793 | 27.724 |
| GRU + actor gate + bilateral | 39.417 | 39.239 | 39.043 | 39.233 ± 0.187 | 55.221 | 15.075 | 53.638 | 28.466 |
| Country ID + actor gate | 39.355 | 38.581 | 38.773 | 38.903 ± 0.403 | 54.645 | 15.115 | 53.740 | 27.593 |
| Country ID + full economics | 39.436 | 38.704 | 38.908 | 39.016 ± 0.378 | 54.782 | 15.192 | 53.737 | 27.797 |
| Country ID + frozen economics | 39.413 | 38.624 | 39.154 | 39.064 ± 0.402 | 54.851 | 15.207 | 53.631 | 28.018 |
| Country ID + shuffled economics | 39.267 | 38.781 | 38.825 | 38.958 ± 0.269 | 54.712 | 15.152 | 53.544 | 27.899 |
| Frozen bilateral features | 39.222 | 38.646 | 38.831 | 38.900 ± 0.294 | 54.628 | 15.132 | 53.721 | 27.631 |
| Shuffled bilateral features | 39.318 | 38.559 | 38.647 | 38.842 ± 0.415 | 54.564 | 15.083 | 53.969 | 27.229 |
| Full economics, frozen | 39.536 | 39.366 | 39.387 | 39.430 ± 0.092 | 55.482 | 15.172 | 53.533 | 28.988 |
| Full economics, shuffled | 39.262 | 38.657 | 38.901 | 38.940 ± 0.305 | 54.761 | 15.034 | 53.657 | 27.730 |
| Frozen national + current bilateral | 39.425 | 39.216 | 39.305 | 39.315 ± 0.105 | 55.313 | 15.141 | 53.492 | 28.782 |
| Current national + frozen bilateral | 39.434 | 39.330 | 39.249 | 39.337 ± 0.093 | 55.381 | 15.095 | 53.606 | 28.686 |

## Paired changes in MRR points

| Variant minus comparison | 42 | 43 | 44 | Mean ± SD |
|---|---:|---:|---:|---:|
| GRU + actor gate + bilateral − Frozen RE-GCN | +0.134 | +0.697 | +0.476 | +0.436 ± 0.284 |
| GRU + actor gate + bilateral − 12-month GRU + actor gate | +0.214 | +0.120 | -0.121 | +0.071 ± 0.173 |
| GRU + actor gate + bilateral − All bilateral features | +0.072 | +0.481 | +0.201 | +0.251 ± 0.209 |
| 12-month GRU + actor gate − 12-month GRU | +0.042 | +0.654 | +0.555 | +0.417 ± 0.328 |
| 12-month GRU + actor gate − Current indicators + actor gate | -0.013 | +0.090 | +0.580 | +0.219 ± 0.316 |
| Country ID + full economics − Country ID + actor gate | +0.081 | +0.123 | +0.134 | +0.113 ± 0.028 |
| Country ID + full economics − Country ID + frozen economics | +0.023 | +0.080 | -0.246 | -0.048 ± 0.174 |
| Country ID + full economics − Country ID + shuffled economics | +0.169 | -0.077 | +0.083 | +0.058 ± 0.125 |
| GRU + actor gate + bilateral − Full economics, frozen | -0.118 | -0.127 | -0.344 | -0.196 ± 0.128 |
| GRU + actor gate + bilateral − Full economics, shuffled | +0.155 | +0.583 | +0.141 | +0.293 ± 0.251 |
| All bilateral features − Frozen bilateral features | +0.123 | +0.112 | +0.011 | +0.082 ± 0.062 |
| All bilateral features − Shuffled bilateral features | +0.027 | +0.200 | +0.194 | +0.140 ± 0.098 |
| Frozen national + current bilateral − Full economics, frozen | -0.110 | -0.150 | -0.082 | -0.114 ± 0.034 |
| GRU + actor gate + bilateral − Current national + frozen bilateral | -0.017 | -0.090 | -0.206 | -0.104 ± 0.095 |
| GRU + actor gate + bilateral − Frozen national + current bilateral | -0.008 | +0.023 | -0.262 | -0.082 ± 0.157 |
| Current national + frozen bilateral − Full economics, frozen | -0.101 | -0.036 | -0.138 | -0.092 ± 0.052 |
