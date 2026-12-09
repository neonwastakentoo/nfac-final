# InvoiceGuard — Результаты Eval-прогона

| Вариант | Провайдер / Модель | Промпт | Skill | pass@any (>=1/3) | pass^3 (3/3) | Avg Latency (ms) | Цена / успешную задачу (USD) |
|---|---|---|---|---|---|---|---|
| **Baseline (single-shot LLM)** | `openai/gpt-4o-mini` | `baseline-v1.0` | OFF | **4/26 (15.4%)** | **4/26 (15.4%)** | 1472.48 ms | `0.00419` |
| **InvoiceGuard (full 6-block system)** | `openai/gpt-4o-mini` | `v1.0` | ON | **25/26 (96.2%)** | **25/26 (96.2%)** | 2986.52 ms | `0.000765` |
| **A/B Variant (Skill disabled)** | `openai/gpt-4o-mini` | `v1.0-no-skill` | OFF | **24/26 (92.3%)** | **24/26 (92.3%)** | 2741.29 ms | `0.000796` |

## Разбивка ошибок по типам
- **Baseline (single-shot LLM)**: `wrong_status`: 35, `no_rag_corpus`: 9, `no_erp_verification`: 6, `missing_flag`: 4, `no_skill`: 3, `unsupported_in_baseline:resilience_crash_resume`: 3, `unsupported_in_baseline:resilience_fallback`: 3, `unsupported_in_baseline:security_rbac_code`: 3
- **InvoiceGuard (full 6-block system)**: `wrong_status`: 3
- **A/B Variant (Skill disabled)**: `wrong_status`: 3, `skill_format_error`: 3
