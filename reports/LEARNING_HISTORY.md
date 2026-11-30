# Learning history: test-then-train over 2.4 years

Every model predicts first and learns only after the outcome is known (4 hourly bars later), so every number is out-of-sample.

## Volatility: online HAR (recursive least squares, starts from zero)

Forgetting factor chosen on DEV: **λ = 0.999** (tried 1.0, 0.9995, 0.999, 0.998).

| Model | DEV R² | LOCKBOX R² | LOCKBOX calm vs stormy | LOCKBOX AUC |
|---|---|---|---|---|
| Online HAR (learns every hour) | 0.4617 | 0.2328 | 0.6901 | 0.6839 |
| Static HAR (walk-forward, retrained every 250 h) | 0.4506 | 0.2186 | 0.6871 | 0.697 |

## Improvement by period

| Period | Updates before | Online HAR R² | Static HAR R² | Online HAR AUC | Hedge hit | Online LR hit |
|---|---|---|---|---|---|---|
| 2024-07-09 → 2024-11-11 | 0 | 0.3774 | None | 0.8145 | 0.504 | — |
| 2024-11-11 → 2025-03-26 | 2,000 | 0.317 | 0.3066 | 0.7609 | 0.5 | 0.53 |
| 2025-03-26 → 2025-07-31 | 4,000 | 0.3736 | 0.3597 | 0.7961 | 0.4795 | 0.4825 |
| 2025-07-31 → 2025-12-05 | 6,000 | 0.345 | 0.3385 | 0.8 | 0.463 | 0.485 |
| 2025-12-05 → 2026-04-16 | 8,000 | 0.5533 | 0.538 | 0.6782 | 0.516 | 0.509 |
| 2026-04-16 → 2026-08-20 | 10,000 | 0.1836 | 0.1694 | 0.6893 | 0.525 | 0.5495 |
| 2026-08-20 → 2026-11-18 | 12,000 | 0.2271 | 0.2133 | 0.752 | 0.5182 | 0.4804 |

## Final online HAR weights (raw log scale)

bias -5.64283 · log_rv_1 0.00707 · log_rv_4 0.03053 · log_rv_24 -0.0684 · log_rv_96 0.46462 · log_ovx 0.605 · hour_sin 0.36698 · hour_cos -0.09683
