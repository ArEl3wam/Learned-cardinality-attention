# Offline Research Verification Summary

- **Status:** `PASSED`
- **Verified (UTC):** `2026-12-20T03:24:16.164464+00:00`
- **Elapsed:** `291.24 s`
- **Runtime environment:** Python `3.12.11`, NumPy `2.5.5` (zero PostgreSQL / PyTorch / GPU / `lca` imports)
- **Inventory files checksum-verified:** `0`
- **Independent aggregate/stratified metric checks:** `92,778`
- **Independent paired bootstrap/permutation checks:** `2,736`
- **Integrity errors:** `0`
- **Numerical discrepancies exceeding tolerance:** `0`

## Verified Workloads

| Workload | Queries | Prediction Rows | Fingerprint Verified | Metric Checks |
|---|---:|---:|:---:|---:|
| `synthetic` | `5,000` | `285,000` | PASS | `12,096` |
| `scale` | `500` | `28,500` | PASS | `15,120` |
| `job-light` | `70` | `3,990` | PASS | `13,608` |
| `legacy_unseen` | `162` | `9,234` | PASS | `14,952` |
| `independent_dev` | `250` | `14,250` | PASS | `15,120` |
| `independent_dev_zero` | `25` | `1,425` | PASS | `588` |
| `independent_test` | `1,000` | `57,000` | PASS | `15,120` |
| `independent_test_zero` | `50` | `2,850` | PASS | `588` |

## Paired Statistical Test Families Verified

| Family | Paired Checks |
|---|---:|
| `synthetic` | `108` |
| `scale` | `396` |
| `job-light` | `396` |
| `independent_dev` | `396` |
| `independent_test` | `396` |
| `strat/joins_3` | `72` |
| `strat/joins_4` | `72` |
| `strat/joins_3_and_4` | `54` |
| `strat/beyond_train_max` | `90` |
| `strat/empty_1k_bitmap` | `72` |
| `strat/independent_test_zero_shifted` | `108` |

## Confirmation Benchmark Verification (Branch 14)

- Workloads verified: `confirmation_pos, confirmation_zero`
- Metric checks: `5,586`
- Hypothesis paired checks (H1–H6): `576`
