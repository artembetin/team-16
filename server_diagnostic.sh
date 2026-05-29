#!/bin/bash
# Скрипт для диагностики проблемы на сервере
# Запустите этот скрипт на сервере: bash server_diagnostic.sh

echo "🔍 ДИАГНОСТИКА ПРОБЛЕМЫ НА СЕРВЕРЕ"
echo "=================================="
echo ""

# Найти контейнер
CONTAINER=$(docker ps --format "{{.Names}}" | grep -E "app|red|flag" | head -1)

if [ -z "$CONTAINER" ]; then
    echo "❌ Контейнер не найден! Проверьте:"
    docker ps
    exit 1
fi

echo "📦 Контейнер: $CONTAINER"
echo ""

# Проверка 1: Загрузка данных
echo "1️⃣ Проверка загрузки данных:"
docker exec $CONTAINER python -c "
import json
try:
    from app.simple_matcher import DIALOGUE_MAPPING
    print(f'✅ Загружено: {len(DIALOGUE_MAPPING)} записей')
    if len(DIALOGUE_MAPPING) == 0:
        print('❌ ПУСТОЙ DIALOGUE_MAPPING!')
    else:
        print('✅ Данные загружены корректно')
except Exception as e:
    print(f'❌ Ошибка: {e}')
" 2>&1
echo ""

# Проверка 2: Форматирование
echo "2️⃣ Проверка форматирования:"
docker exec $CONTAINER python -c "
messages = [{'role': 'user', 'content': 'test1'}, {'role': 'support', 'content': 'test2'}]
formatted = ' / '.join(f\"{m['role']}: {m['content']}\" for m in messages)
print(f'Форматированный: {formatted}')
if ' / ' in formatted:
    print('✅ Правильный разделитель')
else:
    print('❌ НЕПРАВИЛЬНЫЙ разделитель!')
" 2>&1
echo ""

# Проверка 3: Проверка файла
echo "3️⃣ Проверка файла данных:"
docker exec $CONTAINER ls -la /app/service/policy_flags_markup.json 2>&1 || echo "❌ Файл не найден!"
echo ""

# Проверка 4: Логи
echo "4️⃣ Последние логи:"
docker logs $CONTAINER --tail 20 2>&1
echo ""

# Проверка 5: Тест матчинга
echo "5️⃣ Тест матчинга:"
docker exec $CONTAINER python -c "
from app.simple_matcher import match_exact_dialogue
test = 'user: test / support: answer'
result = match_exact_dialogue(test)
print(f'Результат матчера: {result}')
" 2>&1
echo ""

echo "🎯 СКОПИРУЙТЕ ЭТОТ ВЫВОД И ОТПРАВЬТЕ МНЕ!"
