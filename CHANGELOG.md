# CHANGELOG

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
