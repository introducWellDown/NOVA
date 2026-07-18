# ML DEX Service

ML DEX Service — это асинхронный микросервис для сбора, агрегации и интеллектуального анализа метрик пользовательского опыта (Digital Experience Score). Сервис интегрируется с LLM GigaChat для генерации структурированных аналитических дайджестов по состоянию продуктов.

## Возможности

- Приём метрик через REST API и Kafka-топик
- Автоматический расчёт DEX, Tech Score, Sub Scores, Group Scores
- Светофорная индикация (green/yellow/red) по настраиваемым правилам
- ИИ-аналитика на базе GigaChat с горячим обновлением промптов
- Hot-reload промптов без перезапуска сервиса
- Health check с проверкой всех зависимостей (БД, Kafka, LLM)
- Basic Auth для защиты всех эндпоинтов

## Архитектура

```
+-------------+       +------------------------------------------+
|  Источник   |       |           ML DEX Service                 |
|  метрик     |------>|  +----------+   +----------------------+ |
|  (Kafka)    |       |  |  Kafka   |   |   AnalysisService    | |
+-------------+       |  | Consumer |   |  +----------------+  | |
                      |  |  Worker  |   |  |  Calculator    |  | |
+-------------+       |  +----+-----+   |  |  Services      |  | |
|   REST API  |<------|       |         |  +----------------+  | |
|  (FastAPI)  |       |       v         |  +----------------+  | |
+-------------+       |  +----------+   |  |  GigaResponse  |  | |
                      |  | Metrics  |<--|  |  (LLM)         |  | |
                      |  |Repository|-->+-------------------+  | |
                      |  +----+-----+   +----------------------+ |
                      |       |                                  |
                      +-------+----------------------------------+
                              v
                      +--------------+
                      |  PostgreSQL  |
                      |  (asyncpg)   |
                      +--------------+
```

## Технологический стек

- Фреймворк: FastAPI (Python 3.10+)
- БД: PostgreSQL + asyncpg
- Миграции: Alembic (async)
- Очереди: Kafka + aiokafka
- LLM: GigaChat (langchain-gigachat)
- Вычисления: Pandas, NumPy
- Конфигурация: Pydantic V2, pydantic-settings, PyYAML
- Сервер: Uvicorn

## Структура проекта

```
ml_dex/
├── alembic.ini                  # Конфигурация Alembic
── migrations/                  # Миграции БД
│   ├── env.py                   # Async-окружение Alembic
│   ├── script.py.mako           # Шаблон миграций
│   └── versions/
│       └── c8065f665fe7_create_metrics_table.py
│
├── ml_dex/
│   ├── main.py                  # Точка входа, lifespan
│   ├── logging.py               # Настройка логирования
│   │
│   ├── api/                     # REST-эндпоинты
│   │   ├── router.py            # Агрегатор роутеров
│   │   ├── metrics.py           # /metrics/*
│   │   ├── analyze.py           # /analyze/*
│   │   └── system.py            # /system/* (health, reload)
│   │
│   ├── config/
│   │   ├── settings.py          # Pydantic Settings
│   │   ├── .env.local           # Локальные секреты (НЕ в git)
│   │   ├── .env.example         # Шаблон для DevOps
│   │   ├── config.yaml          # Иерархия метрик, лимиты, правила
│   │   ├── config.py            # Загрузчик YAML
│   │   ├── promts.yaml          # Системные промпты для LLM
│   │   └── promts.py            # PromptManager (hot-reload)
│   │
│   ├── dependens/               # FastAPI Depends
│   │   └── dependens.py
│   │
│   ├── models/                  # Pydantic-модели
│   │   ├── metrics_models.py
│   │   ├── MetricsRepository_models.py
│   │   └── AnalyzeService_models.py
│   │
│   ├── repositorys/             # Работа с БД и Kafka
│   │   ├── conn_init.py         # Пул БД, Kafka consumer, LLM
│   │   └── MetricsRepository.py
│   │
│   ├── services/                # Бизнес-логика
│   │   ├── CalculatorServices.py # Математика DEX
│   │   ├── AnalyzeService.py    # Оркестрация анализа
│   │   └── GigaResponse.py      # Работа с LLM
│   │
│   └── workers/
│       └── KafkaConsumerWorker.py  # Фоновый потребитель Kafka
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Схема базы данных

Сервис использует одну таблицу `metrics`:

```sql
CREATE TABLE IF NOT EXISTS metrics (
    id       SERIAL PRIMARY KEY,
    date     DATE    NOT NULL,
    product  TEXT    NOT NULL,
    metric   TEXT    NOT NULL,
    value    REAL    NOT NULL,
    UNIQUE(date, product, metric)
);
```

### Миграции

Миграции управляются через Alembic в асинхронном режиме (`postgresql+asyncpg://`).

Создать новую миграцию:
```bash
alembic revision --autogenerate -m "описание изменений"
```

Применить все миграции:
```bash
alembic upgrade head
```

Откатить последнюю миграцию:
```bash
alembic downgrade -1
```

Посмотреть статус миграций:
```bash
alembic current
alembic history
```

## Зависимости

Все зависимости перечислены в `requirements.txt`. Основные:

```
fastapi>=0.110.0
uvicorn[standard]>=0.27.0
pydantic>=2.5.0
pydantic-settings>=2.1.0
asyncpg>=0.29.0
alembic>=1.13.0
aiokafka>=0.10.0
langchain-gigachat>=0.2.0
pandas>=2.1.0
numpy>=1.26.0
PyYAML>=6.0
```

Установка:
```bash
python -m venv venv
source venv/bin/activate       # Linux/Mac
# или
venv\Scripts\activate          # Windows CMD
# или
.\venv\Scripts\Activate.ps1    # Windows PowerShell

pip install -r requirements.txt
```

## Переменные окружения

### Файл конфигурации

Сервис ищет файл настроек в следующем порядке:
1. Путь, указанный в переменной `ENV_FILE_NAME`
2. `.env` (если существует)
3. `.env.local` (если существует)
4. Переменные окружения ОС (для Docker/K8s)

### Шаблон .env.example

В корне проекта (`ml_dex/config/`) находится файл `.env.example`, содержащий все необходимые переменные окружения с описаниями. Используйте его как шаблон для создания локального `.env.local` или продакшн-конфигурации.

Основные переменные:
- `DATABASE_URL` — строка подключения к PostgreSQL
- `DB_POOL_SIZE` — размер пула соединений
- `KAFKA_BROKERS`, `KAFKA_TOPIC`, `KAFKA_GROUP_ID` — настройки Kafka
- `GIGA_API_KEY` — API-ключ для GigaChat
- `VERIFY_SSL_CERTS`, `SCOPE`, `MODEL`, `TEMPERATURE`, `TIMEOUT` — параметры LLM
- `PROMPT_NAME` — имя активного промпта из `promts.yaml`
- `BASIC_AUTH_USERNAME`, `BASIC_AUTH_PASSWORD` — учётные данные для Basic Auth
- `ENV_FILE_NAME` (опционально) — для переопределения имени файла настроев


## Запуск

### 1. Подготовка окружения

Скопируйте шаблон и заполните секреты:
```bash
cp ml_dex/config/.env.example ml_dex/config/.env.local
```
Отредактируйте `.env.local`: укажите реальные `DATABASE_URL`, `GIGA_API_KEY` и другие значения.

### 2. Применение миграций

```bash
alembic upgrade head
```

### 3. Запуск сервиса

```bash
python -m ml_dex.main
```

Сервис запустится на `http://0.0.0.0:8080`.

### 4. Проверка работоспособности

```bash
curl -u admin:admin http://localhost:8080/api/v1/system/health
```

### 5. Swagger UI

Откройте в браузере: http://localhost:8080/docs

## API Endpoints

Все эндпоинты защищены Basic Auth. Используйте флаг `-u admin:admin` в curl.

### System

| Метод | Путь | Описание |
|-------|------|----------|
| GET | `/api/v1/system/health` | Комплексный health check (БД, Kafka, LLM) |
| POST | `/api/v1/system/reload-prompts` | Hot-reload промптов из `promts.yaml` |

### Metrics

| Метод | Путь | Описание |
|-------|------|----------|
| POST | `/api/v1/metrics/upload` | Загрузка батча метрик |
| GET | `/api/v1/metrics/fetch` | Получение метрик с фильтрацией |
| GET | `/api/v1/metrics/product-names` | Список уникальных продуктов |
| GET | `/api/v1/metrics/metric-names` | Список уникальных метрик |

### Analyze

| Метод | Путь | Описание |
|-------|------|----------|
| GET | `/api/v1/analyze/gigachat_analyze` | ИИ-анализ метрик через GigaChat |

## Примеры использования API

### Загрузка метрик

```bash
curl -X POST "http://localhost:8080/api/v1/metrics/upload" \
  -u admin:admin \
  -H "Content-Type: application/json" \
  -d '{
    "metrics": [
      {
        "date": "2026-06-15",
        "product": "Jazz",
        "metric": "Удовлетворённость пользователей после решения инцидента",
        "value": 82.5
      },
      {
        "date": "2026-06-15",
        "product": "Jazz",
        "metric": "404",
        "value": 15.0
      }
    ]
  }'
```

### Получение метрик

```bash
curl -u admin:admin \
  "http://localhost:8080/api/v1/metrics/fetch?start_date=2026-06-01&end_date=2026-06-15&products=Jazz"
```

### ИИ-анализ

```bash
curl -u admin:admin \
  "http://localhost:8080/api/v1/analyze/gigachat_analyze?start_date=2026-06-01&end_date=2026-06-15&products=Jazz"
```

### Hot-reload промптов

```bash
# После редактирования файла promts.yaml на сервере:
curl -X POST "http://localhost:8080/api/v1/system/reload-prompts" -u admin:admin
```

## Kafka интеграция

Сервис автоматически потребляет сообщения из Kafka-топика, указанного в `KAFKA_TOPIC`.

Формат сообщения:
```json
{
  "date": "2026-06-15",
  "product": "Jazz",
  "metric": "Удовлетворённость пользователей после решения инцидента",
  "value": 82.5
}
```

Воркер `KafkaConsumerWorker` обеспечивает:
- At-least-once delivery (коммит только после успешной записи в БД)
- Автоматическое переподключение с экспоненциальной задержкой
- Валидацию каждой метрики через Pydantic

## Работа с промптами

Промпты для GigaChat хранятся в `ml_dex/config/promts.yaml`.

Горячее обновление без перезапуска:
1. Отредактируйте файл `promts.yaml` на сервере
2. Вызовите эндпоинт:
   ```bash
   curl -X POST http://localhost:8080/api/v1/system/reload-prompts -u admin:admin
   ```
3. Сервис подхватит новую версию промпта

## Health Check

Эндпоинт `/api/v1/system/health` проверяет:

| Компонент | Метод проверки | Критичность |
|-----------|----------------|-------------|
| PostgreSQL | `SELECT 1` + замер latency | Critical (503 при ошибке) |
| Kafka | Проверка состояния воркера | Degraded |
| LLM | Проверка инициализации объекта | Degraded |

Пример ответа:
```json
{
  "status": "healthy",
  "version": "0.5.0",
  "components": {
    "database": {"status": "up", "latency_ms": 2.15},
    "kafka": {"status": "up", "processed_count": 1450, "consumer_active": true},
    "llm": {"status": "up", "model": "GigaChat-2-Max", "initialized": true}
  }
}
```

## Безопасность

- Basic Auth на всех эндпоинтах (защита от timing attacks через `secrets.compare_digest`)
- Секреты хранятся только в `.env.local` / переменных окружения ОС
- Никаких секретов в Git — `.gitignore` настроен корректно
- Валидация входных данных через Pydantic (защита от инъекций, переполнений)
- SSL-сертификаты для GigaChat отключаемы через `VERIFY_SSL_CERTS`

## Возможные решения проблем

### Ошибка `pydantic_core.ValidationError: Field required`

Причина: Не найден файл с настройками.

Решение:
- Убедитесь, что файл `ml_dex/config/.env.local` существует и заполнен
- Либо задайте переменные окружения напрямую (для Docker/K8s)
- В PowerShell используйте `$env:ENV_FILE_NAME = ".env.local"` вместо `set`

### Ошибка подключения к БД

Причина: PostgreSQL недоступен или неверный `DATABASE_URL`.

Решение:
- Проверьте, что PostgreSQL запущен
- Для asyncpg URL должен быть в формате `postgresql://...` (префикс `+asyncpg` добавляется автоматически в `migrations/env.py`)

### Kafka consumer не подключается

Причина: Kafka недоступна или неверные настройки.

Решение:
- Проверьте `KAFKA_BROKERS`, `KAFKA_TOPIC`, `KAFKA_GROUP_ID`
- Убедитесь, что Kafka запущена и топик создан
- Воркер автоматически переподключится с экспоненциальной задержкой

### GigaChat возвращает ошибку

Причина: Неверный API-ключ или проблемы с сетью.

Решение:
- Проверьте `GIGA_API_KEY` в `.env.local`
- Убедитесь, что `VERIFY_SSL_CERTS=False` для корпоративной сети
- Проверьте `SCOPE` (обычно `GIGACHAT_API_PERS`)