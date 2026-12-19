# PostgreSQL vs MSCN vs AttentionMSCN Benchmark Summary

- **Device**: `cpu`
- **Model + Sample Cold-Start Load Time**: `26.0 ms`
- **Sample Fingerprint**: `21221a1d017099d2fe8b800c86f1449f61b860ebc31d3ce045af484fe423b668`

## Overall Q-Error (positive-cardinality queries, true >= 1)

| Workload | Estimator | n | Median | Mean | P90 | P95 | P99 | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| synthetic | PostgreSQL | 5000 | 2.08 | 23.06 | 13.46 | 31.02 | 255.50 | 33,122.0 |
| synthetic | MSCN | 5000 | 1.16 | 3.10 | 3.69 | 7.34 | 31.01 | 1,472.9 |
| synthetic | AttentionMSCN | 5000 | 1.09 | 2.93 | 3.33 | 6.60 | 32.00 | 1,518.6 |
| scale | PostgreSQL | 500 | 2.65 | 568.83 | 194.86 | 562.83 | 1719.90 | 233,863.0 |
| scale | MSCN | 500 | 1.43 | 43.37 | 48.59 | 201.03 | 920.19 | 4,279.2 |
| scale | AttentionMSCN | 500 | 1.18 | 34.23 | 40.10 | 181.15 | 591.73 | 2,946.1 |
| job-light | PostgreSQL | 70 | 6.90 | 154.81 | 153.27 | 772.92 | 2861.33 | 3,378.2 |
| job-light | MSCN | 70 | 2.71 | 41.88 | 39.76 | 269.17 | 737.30 | 741.6 |
| job-light | AttentionMSCN | 70 | 2.09 | 94.40 | 31.32 | 169.11 | 1953.03 | 4,921.4 |
| unseen | PostgreSQL | 150 | 3.10 | 793.51 | 150.78 | 572.91 | 28779.07 | 51,812.0 |
| unseen | MSCN | 150 | 1.70 | 8.41 | 21.35 | 35.19 | 69.71 | 220.6 |
| unseen | AttentionMSCN | 150 | 1.62 | 24.74 | 35.85 | 73.38 | 382.78 | 1,480.1 |

## Q-Error Grouped by Number of Joins (P95 / Median)

| Workload | Joins | n | PG Median / P95 | MSCN Median / P95 | Attn Median / P95 |
|---|---:|---:|---:|---:|---:|
| synthetic | 0 | 1274 | 1.19 / 35.27 | 1.04 / 9.71 | 1.04 / 9.37 |
| synthetic | 1 | 1411 | 1.64 / 17.91 | 1.20 / 6.30 | 1.09 / 5.56 |
| synthetic | 2 | 2315 | 3.34 / 37.11 | 1.20 / 7.32 | 1.12 / 6.32 |
| scale | 0 | 115 | 1.03 / 7.53 | 1.15 / 3.67 | 1.08 / 4.14 |
| scale | 1 | 115 | 1.36 / 7.63 | 1.25 / 3.77 | 1.06 / 3.27 |
| scale | 2 | 107 | 3.07 / 18.89 | 1.19 / 2.43 | 1.08 / 2.49 |
| scale | 3 | 88 | 19.99 / 335.09 | 5.77 / 57.42 | 5.58 / 39.32 |
| scale | 4 | 75 | 207.60 / 1774.21 | 85.56 / 1114.59 | 84.75 / 731.09 |
| job-light | 1 | 3 | 1.10 / 1.16 | 1.36 / 1.42 | 1.08 / 1.11 |
| job-light | 2 | 32 | 2.55 / 9.48 | 1.27 / 8.41 | 1.06 / 2.78 |
| job-light | 3 | 23 | 24.02 / 158.68 | 8.44 / 34.59 | 3.13 / 25.45 |
| job-light | 4 | 12 | 95.77 / 2966.19 | 75.67 / 738.16 | 70.53 / 2555.31 |
| unseen | 0 | 30 | 1.02 / 6.61 | 1.21 / 9.68 | 1.12 / 7.17 |
| unseen | 1 | 30 | 1.18 / 3.64 | 1.23 / 5.51 | 1.12 / 4.90 |
| unseen | 2 | 30 | 3.43 / 61.09 | 1.41 / 3.33 | 1.40 / 2.48 |
| unseen | 3 | 30 | 9.32 / 289.09 | 4.33 / 18.61 | 4.94 / 59.56 |
| unseen | 4 | 30 | 108.64 / 30498.22 | 20.25 / 70.48 | 28.02 / 223.18 |

## Q-Error Grouped by Number of Predicates (P95 / Median)

| Workload | Predicates | n | PG Median / P95 | MSCN Median / P95 | Attn Median / P95 |
|---|---:|---:|---:|---:|---:|
| synthetic | 1 | 1239 | 1.08 / 28.62 | 1.10 / 7.62 | 1.05 / 7.22 |
| synthetic | 2 | 1978 | 2.02 / 28.65 | 1.13 / 7.83 | 1.07 / 7.52 |
| synthetic | 3 | 1268 | 2.62 / 35.43 | 1.19 / 6.61 | 1.13 / 5.84 |
| synthetic | 4+ | 515 | 2.75 / 50.05 | 1.28 / 8.61 | 1.21 / 5.83 |
| scale | 0 | 14 | 2.37 / 153.32 | 1.50 / 443.77 | 1.17 / 251.38 |
| scale | 1 | 198 | 1.08 / 269.45 | 1.28 / 207.47 | 1.10 / 174.86 |
| scale | 2 | 144 | 2.42 / 303.42 | 1.28 / 109.12 | 1.11 / 102.07 |
| scale | 3 | 72 | 6.99 / 556.74 | 4.12 / 223.16 | 3.11 / 231.31 |
| scale | 4+ | 72 | 14.76 / 1341.85 | 5.47 / 165.04 | 5.39 / 146.97 |
| job-light | 1 | 12 | 3.17 / 9.94 | 1.28 / 5.46 | 1.05 / 4.05 |
| job-light | 2 | 25 | 2.36 / 136.48 | 1.42 / 36.10 | 1.24 / 27.33 |
| job-light | 3 | 19 | 41.59 / 546.51 | 13.62 / 397.03 | 11.26 / 272.38 |
| job-light | 4+ | 14 | 21.15 / 2891.29 | 8.72 / 458.97 | 2.53 / 1898.83 |
| unseen | 0 | 6 | 1.00 / 1.07 | 1.75 / 9.78 | 2.19 / 7.77 |
| unseen | 1 | 20 | 1.08 / 13.95 | 1.14 / 7.53 | 1.08 / 16.47 |
| unseen | 2 | 62 | 1.67 / 107.85 | 1.35 / 25.72 | 1.25 / 27.31 |
| unseen | 3 | 35 | 7.69 / 1727.16 | 3.74 / 25.94 | 3.31 / 145.21 |
| unseen | 4+ | 27 | 22.16 / 842.42 | 7.15 / 52.68 | 14.35 / 102.29 |

## Performance When No Sampled Rows Qualify (Zero-Sample-Match vs Non-Zero)

| Workload | Bucket | n | PG Median / P95 | MSCN Median / P95 | Attn Median / P95 |
|---|---|---:|---:|---:|---:|
| synthetic | zero_sample_match | 1039 | 5.21 / 246.00 | 2.99 / 28.37 | 2.80 / 30.72 |
| synthetic | nonzero_sample_match | 3961 | 1.81 / 12.89 | 1.11 / 1.95 | 1.06 / 1.61 |
| scale | zero_sample_match | 62 | 6.31 / 613.63 | 4.22 / 62.20 | 3.88 / 41.47 |
| scale | nonzero_sample_match | 438 | 2.14 / 562.02 | 1.32 / 213.73 | 1.14 / 215.63 |
| job-light | zero_sample_match | 12 | 7.97 / 2966.19 | 5.12 / 501.50 | 2.51 / 2363.84 |
| job-light | nonzero_sample_match | 58 | 6.58 / 163.70 | 2.56 / 73.58 | 1.92 / 67.13 |
| unseen | zero_sample_match | 29 | 10.00 / 32647.16 | 5.46 / 69.77 | 7.39 / 394.06 |
| unseen | nonzero_sample_match | 121 | 1.87 / 171.52 | 1.47 / 29.85 | 1.33 / 42.26 |

## Zero-Cardinality Queries (reported separately; shifted q-error = max(pred, 1) / 1)

| Workload | Estimator | n | Median Shifted Q-err | Mean Shifted Q-err | P95 Shifted Q-err | Max Shifted Q-err |
|---|---|---:|---:|---:|---:|---:|
| unseen | PostgreSQL | 12 | 1.00 | 1054.67 | 5690.65 | 12,641.0 |
| unseen | MSCN | 12 | 120.50 | 733.17 | 2953.20 | 3,523.0 |
| unseen | AttentionMSCN | 12 | 103.50 | 902.25 | 3051.80 | 3,109.0 |

## Warm Per-Query Latency Breakdown (median ms)

| Workload | Parse | Bitmaps | Encode | MSCN NN | Attn NN | MSCN Total | Attn Total | PG EXPLAIN | PG Plan (reported) | Actual Exec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| synthetic | 1.050 | 0.039 | 0.078 | 0.411 | 0.761 | 1.568 | 1.909 | 0.498 | 0.185 | 234.278 |
| scale | 1.168 | 0.041 | 0.085 | 0.439 | 0.800 | 1.764 | 2.121 | 0.663 | 0.326 | 267.003 |
| job-light | 1.463 | 0.070 | 0.128 | 0.654 | 0.998 | 2.354 | 2.723 | 1.113 | 0.578 | 742.510 |
| unseen | 1.367 | 0.046 | 0.090 | 0.441 | 0.826 | 2.014 | 2.431 | 0.791 | 0.382 | 165.825 |
