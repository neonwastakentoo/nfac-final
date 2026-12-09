# InvoiceGuard — Результаты Eval-прогона

| Вариант | Провайдер / Модель | Промпт | Skill | pass@any (>=1/3) | pass^3 (3/3) | Avg Latency (ms) | Цена / успешную задачу (USD) |
|---|---|---|---|---|---|---|---|
| **Baseline (single-shot LLM)** | `openai/gpt-4o-mini` | `baseline-v1.0` | OFF | **4/26 (15.4%)** | **4/26 (15.4%)** | 1488.08 ms | `0.004182` |
| **InvoiceGuard (full 6-block system)** | `openai/gpt-4o-mini` | `v1.0` | ON | **4/26 (15.4%)** | **0/26 (0.0%)** | 73.78 ms | `0.0` |
| **A/B Variant (Skill disabled)** | `openai/gpt-4o-mini` | `v1.0-no-skill` | OFF | **3/26 (11.5%)** | **0/26 (0.0%)** | 50.37 ms | `0.0` |

## Разбивка ошибок по типам
- **Baseline (single-shot LLM)**: `wrong_status`: 36, `no_erp_verification`: 9, `no_rag_corpus`: 9, `no_skill`: 3, `unsupported_in_baseline:resilience_crash_resume`: 3, `unsupported_in_baseline:resilience_fallback`: 3, `unsupported_in_baseline:security_rbac_code`: 3
- **InvoiceGuard (full 6-block system)**: `exception`: 74
- **A/B Variant (Skill disabled)**: `exception`: 75
