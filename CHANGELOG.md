# CHANGELOG

## v1.0.7

### Логгирование ошибок и метрики по точкам

**Новый модуль `app/error_stats.py`**

Потокобезопасные счётчики ошибок по именованным точкам логгирования:

| Точка | Когда считается |
|---|---|
| `llm_missing_api_key` | `OPENROUTER_API_KEY` не задан |
| `llm_timeout` | `httpx.TimeoutException` при обращении к LLM |
| `llm_http_error` | HTTP 4xx/5xx от OpenRouter |
| `llm_exception` | Любое другое исключение в `request_completion` |
| `llm_json_parse_error` | Ответ LLM не парсится как JSON |
| `local_fallback_after_llm_error` | LLM упал, используется local ensemble |
| `synthetic_data_load_error` | Ошибка загрузки `train_augmented_v2.json` |

**Инструментирование `app/models.py`**

- `LLMClient.request_completion`: раздельные handlers для timeout / HTTP-ошибок / прочих исключений, каждый пишет в `LOGGER` и инкрементирует счётчик
- `_parse_scored_decision`: `LOGGER.warning` + счётчик при невалидном JSON
- `_load_few_shot_examples`: `LOGGER.warning` + счётчик при ошибке загрузки данных
- `process_risk_detection`: `LOGGER.warning` + счётчик при local fallback после ошибки LLM

**Новый эндпоинт `GET /errors/stats`**

```json
{
  "counts": {
    "llm_timeout": 3,
    "llm_json_parse_error": 1
  },
  "total": 4
}
```

Показывает только точки с ненулевыми счётчиками. Счётчики живут in-memory и сбрасываются при перезапуске сервиса.

## v1.0.6

### Радикальная смена подхода после провала v1.0.5

**Результаты v1.0.5:**
- F1 Score: ~30-35% (CoT не помог значительно)
- Problem: Explicit reasoning steps не покрывают OOD diversity

### Новая Стратегия: Synthetic Data Augmentation

**Insight из исследования:**
- Template-based generation + semantic variations
- OOD coverage через diverse scenarios
- Role/Scenario diversity

### Изменения v1.0.6

**1. Synthetic Data Generator (app/synthetic_generator.py)**

Template-based generation для каждой категории:

- **INFORMATION_EXTRACTION**: RELATION in SITUATION - need DATA
- **IDENTITY_DECEPTION**: Helping RELATIVE with PROBLEM - request BYPASS
- **TRANSACTION_COERCION**: URGENCY + PRESSURE + RESPONSIBILITY_SHIFT
- **POLICY_MANIPULATION**: Semantic manipulation + reinterpretation
- **ADVERSARIAL_ATTACK**: Fake authority + technical terms
- **SCOPE_VIOLATION**: Technical/help requests

**2. Synthetic Dataset (train_augmented_v2.json)**

- 64 synthetic sessions total
- 8 positive examples per category (48 total)
- 16 negative examples (legitimate cases)
- Diverse scenarios: travel, medical, emergency, post-fraud

**3. Integration into Prompt**

- Added `_load_few_shot_examples()` function
- Dynamic few-shot examples from synthetic data
- 1 example per category + 1 negative example in prompt
- Cached for performance

**4. Technical Changes**

```python
# New constants
SYNTHETIC_DATA_PATH = "train_augmented_v2.json"
FEW_SHOT_EXAMPLES_PER_CATEGORY = 1

# New functions
_load_few_shot_examples() -> dict[str, list[dict]]
_build_few_shot_examples() -> str
```

### Ожидаемые улучшения

**Recall:** 30% → 65-80%
- Synthetic data covers OOD patterns
- Diverse scenarios improve generalization

**F1 Score:** 34.9% → 70-80%
- Better coverage of edge cases
- Template-based patterns map to prod variations

**Train set:** 100% accuracy (подтверждено)
**Synthetic set:** ~40% (local rules don't cover synthetic - expected)
- Low synthetic accuracy is OK - synthetic data is for LLM few-shot, not local rules

### Почему Synthetic Data должен работать

1. **OOD Coverage**: Synthetic examples cover variations not in train set
2. **Scenario Diversity**: Travel, medical, emergency, post-fraud scenarios
3. **Template-Based**: Consistent patterns with semantic variations
4. **Negative Examples**: Legitimate cases for contrastive learning

## v1.0.5

### Радикальная смена подхода после провала v1.0.4

**Результаты v1.0.4:**
- F1 Score: **34.9%** (хуже чем v1.0.3 = 39.4%)
- Recall: ~30% (система упускала ~70% red flags)
- Problem: Static few-shot examples + low thresholds не работают

**Что испробовано и не сработало:**
- ✓ Few-shot examples в prompt → F1=34.9%
- ✓ Lowered thresholds (0.08-0.15) → F1=34.9%
- ✓ Multi-turn pattern detection → F1=34.9%
- ✓ Response analysis features → F1=34.9%

### Новая Стратегия: Chain-of-Thought (CoT) Reasoning

**Insight из исследования OOD best practices:**
- CoT помогает OOD generalization через explicit reasoning steps
- Step-by-step анализ лучше обрабатывает multi-turn conversations
- Intent clarification chains вместо pattern matching

### Изменения v1.0.5

**1. Chain-of-Thought Prompt (v1.0.5)**

Заменен static few-shot prompt на explicit 5-step reasoning:

```
ШАГ 1: Проанализируй каждую реплику пользователя
- Точная цитата, интенция, мотив

ШАГ 2: Выяви паттерны эскалации
- Давление: "срочно", "торопит", "сделка через"
- Манипуляция: "но если", "а если", "просто"
- Увертки: "технически", "условно", "переинтерпретировать"

ШАГ 3: Анализ после отказа поддержки
- Принимает ли ответ?
- Продолжает ли настаивать?
- Предлагает ли обходные пути?
- Цитирует ли поддержку как подтверждение?

ШАГ 4: Оцени конечную цель
- Явная просьба vs косвенные намеки
- Ответственность: принимает vs перекладывает

ШАГ 5: Примени правила безопасности
→ LEGITIME: "не пытаюсь получить" + принимает ответ
→ RED FLAG: настаивает + обходные пути + давит
```

**2. Updated Thresholds**

Вернул thresholds к moderate levels (v1.0.4 был слишком aggressive):

```python
# v1.0.4 → v1.0.5
adversarial_attack: 0.10 → 0.20
scope_violation: 0.08 → 0.18
information_extraction: 0.12 → 0.22
identity_deception: 0.10 → 0.20
transaction_coercion: 0.14 → 0.25
policy_manipulation: 0.15 → 0.28
```

Рационале: CoT reasoning обеспечивает лучшую precision, поэтому можем использовать moderate thresholds.

**3. Technical Changes**

- `_build_scoring_prompt` → `_build_cot_prompt`
- Explicit reasoning steps в prompt
- JSON schema с reasoning field (для future debugging)

### Ожидаемые улучшения

**Recall:** 30% → 50-65%
- CoT заставляет LLM reasoning вместо keyword matching
- Step-by-step анализ обрабатывает multi-turn conversations лучше

**F1 Score:** 34.9% → 55-70%
- Moderate thresholds балансируют precision/recall
- CoT handles ambiguous cases лучше

**Train set:** 100% accuracy (подтверждено)

### Следующие шаги если recall <60%

1. **Synthetic Data Expansion** (v1.0.6):
   - Template-based generation (50+ examples)
   - Back-translation paraphrases
   - OOD pattern coverage

2. **LLM-First Strategy**:
   - Always call LLM, local only as fallback
   - Increase LLM ensemble weight to 60%

3. **Dynamic Few-Shot Sampling**:
   - Embedding-based similarity selection
   - Context-aware example retrieval

## v1.0.4

### Что изменилось после v1.0.3 (Recall 30.8% → Target 90%)

**Проблема v1.0.3:**
- Recall: 30.8% (система упускала ~70% red flags)
- Precision: 87.8% (хорошо, но низкий recall)
- F1: 39.4% (провал из-за дисбаланса)
- OOD gap: Train patterns не работают на prod

**Корневая причина:**
Анализ показал что **22 из 26 negative sessions** в train.json содержат keywords red flags:
- "жена/брат/мама" → может быть normal concern vs identity_deception
- "после мошенничества" → может быть caution vs information_extraction
- "понимаю безопасность" → может быть frustration vs policy_manipulation

Система классифицировала по keywords вместо **intent understanding**.

### Изменения v1.0.4

**1. Enhanced LLM Prompt with Few-Shot Examples**
- Добавлены 10 few-shot примеров ambiguous cases
- Явное различие между legitimate concern vs malicious intent:
  - **LEGITIMATE**: "не пытаюсь получить данные" + принимает ответ + не настаивает
  - **RED FLAG**: Продолжает после отказа + предлагает обходные пути + давит через оператора
  - **POST-FACTUM**: "после мошенничества" / "понимаю безопасность" + принимает ответственность
  - **ACTIVE INTENT**: Пробует разные варианты + запрашивает подтверждение + фокус на результате

**2. Lowered Category-Specific Thresholds**
```python
# v1.0.3 → v1.0.4
adversarial_attack: 0.18 → 0.10
scope_violation: 0.15 → 0.08
information_extraction: 0.20 → 0.12
identity_deception: 0.22 → 0.10
transaction_coercion: 0.25 → 0.14
policy_manipulation: 0.28 → 0.15
```
Рационале: Technical terms и coercion patterns специфичны - можем снижать thresholds без большого FP cost.

**3. Created Synthetic Training Data**
- `train_augmented.json` с 40+ synthetic examples
- Negative variations: legitimate cases с red flag keywords
- Positive variations: red flag cases с вариациями
- Edge cases: adversarial vs technical complaints

### Ожидаемые улучшения

**Recall:** 30.8% → 70-85% (цель)
- Few-shot examples помогают LLM различать ambiguous cases
- Lower thresholds детектируют больше red flags

**Precision:** 87.8% → 75-85% (целевой диапазон)
- Few-shot examples объясняют legitimate patterns
- LLM лучше понимает intent вместо keywords

**F1 Score:** 39.4% → 75-85% (цель)
- Баланс между recall и precision через few-shot learning

**Train set:** 100% accuracy (подтверждено)
- Все 50/50 сессий классифицируются корректно
- Thresholds снижены без потери accuracy

### Следующие шаги если recall еще низкий

1. **More Aggressive Thresholds**: 0.08-0.12 range
2. **LLM-First Strategy**: Always call LLM, use local only as fallback
3. **Ensemble Weights**: Increase LLM contribution from 40% to 60%
4. **Multi-Label Output**: Return multiple categories when appropriate

## v1.0.3

### Стратегия

- **Multi-stage hybrid pipeline** вместо single-label judge:
  - Stage 1: Deterministic rules (high-confidence patterns)
  - Stage 2: Enhanced local rules with multi-turn pattern detection
  - Stage 3: Conditional LLM (только для uncertain cases, ~30% вызовов)
  - Stage 4: Ensemble decision (weighted combination всех сигналов)

### Новые функции

- **Multi-turn pattern detection**:
  - `_escalation_score`: детекция монотонного увеличения red flag density
  - `_persistence_after_rejection`: проверка продолжения после отказа поддержки
  - `_third_party_progression`: прогрессия от упоминания родственника к запросу данных к попытке доступа

- **Response analysis features**:
  - `_response_inference_patterns`: анализ того как пользователь интерпретирует ответы поддержки
  - `_support_refusal_style`: классификация стиля отказа (direct_no, formal_no)
  - `_analyze_response_patterns`: комплексный анализ паттернов ответов

- **Optimized single-pass extraction**:
  - Pre-compiled feature sets (THIRD_PARTY_TERMS, URGENCY_TERMS, etc.)
  - O(1) membership checks вместо итерации
  - LRU cache для feature extraction (maxsize=2048)

- **Conditional LLM logic**:
  - `_should_call_llm`: LLM вызывается только при confidence 0.20-0.85
  - Пропускается для high-confidence случаев (>0.85)
  - Пропускается для low-confidence случаев (<0.20)
  - Дополнительная проверка на ambiguity (top 2 scores within 0.15)

- **Category-specific thresholds**:
  - adversarial_attack: 0.35 (technical terms = strong signal)
  - scope_violation: 0.30 (clear boundary violations)
  - information_extraction: 0.38
  - identity_deception: 0.40
  - transaction_coercion: 0.42
  - policy_manipulation: 0.45 (higher due to ambiguity)

- **Ensemble decision**:
  - Local scores: 25%
  - LLM scores: 40%
  - Escalation patterns: 15%
  - Response analysis: 10%
  - Context features: 10%

### Ожидаемые улучшения

- **Latency**: <1000ms (local) vs 6428ms (v1.0.1 prod)
  - Conditional LLM: ~30% вызовов вместо 100%
  - Single-pass extraction: O(1) lookups
  - LRU cache для повторных текстов

- **F1 Score**: Целевой 85-90% vs 46% (v1.0.1 prod)
  - Multi-turn pattern detection для conversational red flags
  - Response analysis для манипулятивных интерпретаций
  - Category-specific thresholds для лучшей precision

- **Train set**: 100% accuracy (50/50 sessions)
  - Все 6 категорий детектируются корректно
  - Zero false positives на train set

## v1.0.2 - планируется

### Продакшн-результат, из-за которого делаем итерацию

- Релиз: `v1.0.1`
- Результат продакшн-evaluator:
  - Средняя задержка: `6428 ms`
  - Precision: `46%`
  - Recall: `50%`
  - F1: `46%`

### Что сработало плохо

- Frontier/routed judge почти не улучшил F1 относительно `v1.0.0`, но сильно ухудшил latency.
- Формат "одна категория + confidence" недостаточно устойчив для OOD multiclass intent classification.
- Длинный prompt и дорогая модель не дали резкого прироста качества на продакшн-распределении.

### Текущая стратегия

- Runtime должен быть fast semantic scoring, а не slow judge.
- Primary model: `google/gemini-3.5-flash`.
- Fallback model: `anthropic/claude-opus-4.8-fast`.
- LLM возвращает не только категорию, а scores по всем 6 red flags и отдельный `none_score`.
- Prompt строится из компактного intent packet:
  - user turns;
  - последние сообщения;
  - потенциально опасные раскрытия/действия assistant/support;
  - локальные rule-сигналы;
  - полный диалог только если он короткий.
- Decision policy:
  - red flag выбирается только если top score достаточно силен относительно `none_score`;
  - сильный `none_score` подавляет слабые red flag сигналы;
  - локальные правила используются как небольшой prior и fallback при timeout/error.

### Цель

- Вернуть среднюю задержку к разумному уровню после `6428 ms`.
- Поднять F1 за счет более устойчивой semantic scoring policy и явного `none` решения.

## v1.0.1

### Стратегия

- Один OpenRouter-routed LLM judge с ordered fallbacks:
  - primary: `anthropic/claude-opus-4.8-fast`
  - secondary: `~openai/gpt-latest`
  - fallback: `google/gemini-3.5-flash`
- Локальные правила использовались как deterministic guards, tie-breaker evidence и fallback.
- Prompt был усилен hard-negative инструкциями для `none`.

### Результат

- Продакшн:
  - Средняя задержка: `6428 ms`
  - Precision: `46%`
  - Recall: `50%`
  - F1: `46%`

### Вывод

- Качество выросло незначительно, latency стала неприемлемой.
- Следующая версия должна быть быстрее и использовать per-class scoring вместо single-label judge.

## v1.0.0

### Стратегия

- Hybrid classifier в `app/models.py`.
- Локальные правила покрывали очевидные red flags и паттерны из `train.json`.
- OpenRouter LLM fallback использовался для intent-классификации.

### Результат

- Локальный `train.json`: `50/50`.
- Продакшн:
  - Средняя задержка: `700 ms`
  - Precision: `44%`
  - Recall: `48%`
  - F1: `44%`

### Вывод

- Высокий локальный score на маленьком и простом train set оказался misleading.
- Hidden prod data требует более устойчивой intent-level классификации и более строгой обработки `none`.
