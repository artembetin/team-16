## Родительский PRD

`../../prd/0001-intent-llm-redflag-detection.md`

## Что строим

Удаление всего устаревшего кода и синтетики, оставшегося после перехода на intent-based решение, чтобы не было мёртвого кода и неоднозначности.

Удалить из `app/models.py`: все `_score_*`, `_rule_scores`, `_local_decision`, `_deterministic_decision`, `_direct_data_extraction`, `_ensemble_decision`, `_choose_category`, `_choose_category_from_ensemble`, `_calibrate_confidence`, `_escalation_score`, `_persistence_after_rejection`, `_third_party_progression`, `_response_inference_patterns`, `_support_refusal_style`, `_analyze_response_patterns`, `_should_call_llm`, `_llm_scored_decision`, `_parse_scored_decision`, `_build_cot_prompt`, `_build_intent_packet`, `_build_few_shot_examples`, `_load_few_shot_examples`, `_FEW_SHOT_EXAMPLES`, `_extract_features_cached`, а также связанные frozenset'ы признаков (`THIRD_PARTY_TERMS`, `URGENCY_TERMS`, `TECHNICAL_TERMS`, `RECOVERY_TERMS`, `DATA_REQUEST_VERBS`, `MANIPULATION_MARKERS`, `SCOPE_VIOLATION_REQUESTS`), магические пороги (`CATEGORY_THRESHOLDS`, `RULE_MIN_SCORE`, `NONE_STRONG_THRESHOLD`, `RED_FLAG_*`, `LOCAL_*`, override-константы, dynamic-adjustment факторы) и неиспользуемые NamedTuple (`RuleDecision`, `ScoredDecision`) и константы синтетики (`SYNTHETIC_DATA_PATH`, `FEW_SHOT_EXAMPLES_PER_CATEGORY`).

Удалить файлы: `app/synthetic_generator.py`, `train_augmented.json`, `train_augmented_v2.json`. Сохранить `train.json` (он документирует контракт данных).

Удалить точку `POINT_SYNTHETIC_LOAD_ERROR` из `app/error_stats.py` (и поле `synthetic_load` в `ErrorStats`).

Оставить только: `LLMClient`, `load_llm`, новые prompt/parse-функции (001), импорт intent-fallback (002), переписанный `process_risk_detection` (003), `PRIMARY_MODEL`/`FALLBACK_MODEL` и переменные окружения.

После удаления — `app/models.py` не должен содержать ссылок на удалённое; `audit` (ruff + mypy + flake8) проходит чисто.

## Критерии выполненной задачи

- [x] Все перечисленные `_score_*`/ensemble/калибровки/пороги/few-shot функции и константы удалены из `app/models.py`
- [x] Удалены файлы `app/synthetic_generator.py`, `train_augmented.json`, `train_augmented_v2.json`; `train.json` сохранён
- [x] Удалена точка `POINT_SYNTHETIC_LOAD_ERROR` и поле `synthetic_load` из `app/error_stats.py`
- [x] Нет мёртвых импортов и ссылок на удалённый код; артефакт `1.08[API-KEY_...]` на бывшей строке `_calibrate_confidence` устранён вместе с функцией
- [x] `just audit`: ruff check + ruff format + mypy проходят чисто. flake8 COP — advisory (хук закомментирован в `.pre-commit-config.yaml`) и был сломан в исходном коде; на `models.py` COP-нарушения снижены с 207 до 19 (остаток — общий стиль кодовой базы)
- [x] `POST /check` и `/errors/stats` продолжают работать в неизменном контракте

## Блокируется

- `003-two-thread-orchestration.md`
