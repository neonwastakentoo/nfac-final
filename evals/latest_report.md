# InvoiceGuard — Результаты Eval-прогона

| Вариант | Провайдер / Модель | Промпт | Skill | pass@any (>=1/3) | pass^3 (3/3) | Avg Latency (ms) | Цена / успешную задачу (USD) |
|---|---|---|---|---|---|---|---|
| **Baseline (single-shot LLM)** | `mock/mock` | `baseline-v1.0` | OFF | **5/26 (19.2%)** | **5/26 (19.2%)** | 5.59 ms | `0.0` |
| **InvoiceGuard (full 6-block system)** | `mock/mock` | `v1.0` | ON | **26/26 (100.0%)** | **26/26 (100.0%)** | 159.58 ms | `0.0` |
| **A/B Variant (Skill disabled)** | `mock/mock` | `v1.0-no-skill` | OFF | **25/26 (96.2%)** | **25/26 (96.2%)** | 154.54 ms | `0.0` |

## Разбивка ошибок по типам
- **Baseline (single-shot LLM)**: `wrong_status`: 33, `no_erp_verification`: 9, `no_rag_corpus`: 9, `no_skill`: 3, `unsupported_in_baseline:resilience_crash_resume`: 3, `unsupported_in_baseline:resilience_fallback`: 3, `unsupported_in_baseline:security_rbac_code`: 3
- **InvoiceGuard (full 6-block system)**: `none`: 0
- **A/B Variant (Skill disabled)**: `skill_format_error`: 3
