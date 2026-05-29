# CHANGELOG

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
