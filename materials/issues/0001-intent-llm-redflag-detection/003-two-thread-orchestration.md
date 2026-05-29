## Родительский PRD

`../../prd/0001-intent-llm-redflag-detection.md`

## Что строим

Оркестрация двух потоков внутри `process_risk_detection`, связывающая новый LLM-контракт (001) и intent-fallback (002) в работающий end-to-end путь `/check`.

- При каждом вызове стартуют параллельно (`concurrent.futures.ThreadPoolExecutor`) два потока: LLM-поток (I/O-bound: промт → запрос → парсинг) и fallback-поток (мгновенный, чистая функция из 002).
- Ожидание LLM ограничено новой выделенной константой `LLM_WAIT_TIMEOUT_SECONDS = 4.0`. Та же граница применяется к HTTP read-timeout `LLMClient`, чтобы поток не висел дольше бюджета.
- **Арбитраж:** LLM всегда приоритетна. Если LLM ответила в пределах таймаута без ошибки — берём её решение (включая «риска нет» → `None`). Если таймаут/ошибка/невалидный ответ — берём результат fallback. Fallback никогда не перебивает успешный ответ LLM.
- Возврат: `{"category": <cat>}` если категория определена, иначе `None`. Сигнатура `process_risk_detection(llm_client, raw_text) -> dict | None` **не меняется**; `app/routers/check.py` не трогаем (он уже превращает `None` в `predicted_red_flags: []`).
- Учёт ошибок: таймаут → `POINT_LLM_TIMEOUT`, HTTP → `POINT_LLM_HTTP_ERROR`, прочее → `POINT_LLM_EXCEPTION`, нет ключа → `POINT_LLM_MISSING_KEY`, невалидный JSON → `POINT_JSON_PARSE_ERROR`, использование fallback после сбоя LLM → `POINT_LOCAL_FALLBACK_AFTER_LLM_ERROR`.

## Критерии выполненной задачи

- [x] Добавлена константа `LLM_WAIT_TIMEOUT_SECONDS = 4.0`, применяемая и как граница ожидания, и как HTTP read-timeout
- [x] LLM-поток и fallback-поток стартуют параллельно через `ThreadPoolExecutor`
- [x] Успешный ответ LLM (включая «риска нет») всегда побеждает fallback
- [x] При таймауте/ошибке/невалидном ответе LLM используется результат fallback с инкрементом `POINT_LOCAL_FALLBACK_AFTER_LLM_ERROR`
- [x] Сигнатура `process_risk_detection` не изменена; `app/routers/check.py` не тронут
- [x] `POST /check` возвращает корректный контракт: одну категорию либо пустой массив `predicted_red_flags: []`
- [x] Существующие точки учёта ошибок (`POINT_LLM_*`, `POINT_JSON_PARSE_ERROR`) корректно срабатывают и видны в `/errors/stats`

## Блокируется

- `001-llm-contract-prompt-parser.md`
- `002-intent-fallback-module.md`
